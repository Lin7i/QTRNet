from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from .initialization import init_weights

class ChannelAttention(nn.Module):

    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.ReLU1 = nn.ReLU(inplace = True)
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.ReLU1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.ReLU1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class LearnableQueryAttention(nn.Module):
    def __init__(self, channels, num_queries=4, num_heads=4, dropout=0.1, *, variant="original", alpha=0.5):
        super(LearnableQueryAttention, self).__init__()
        self.channels = channels
        self.num_queries = num_queries
        self.variant = variant
        self.alpha = alpha
        if self.variant == "split_feedback":
            self.feedback_tokens = nn.Parameter(torch.empty(1,num_queries,channels))
            nn.init.xavier_uniform_(self.feedback_tokens)

        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, channels))
        nn.init.xavier_uniform_(self.query_tokens)

        self.cross_attn_extract = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm_extract = nn.LayerNorm(channels)
        self.ffn_extract = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels * 2, channels)
        )
        self.norm_extract2 = nn.LayerNorm(channels)

        self.cross_attn_spread = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm_spread = nn.LayerNorm(channels)
        self.ffn_spread = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels * 2, channels)
        )
        self.norm_spread2 = nn.LayerNorm(channels)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape
        N = H * W
        if self.variant == "alpha0": return x

        x_flat = x.flatten(2).permute(0, 2, 1)

        queries = self.query_tokens.expand(B, -1, -1)
        if self.variant == "feature_query":
            queries = torch.nn.functional.adaptive_avg_pool1d(x_flat.transpose(1,2),self.num_queries).transpose(1,2)
        if getattr(self,"dense_control",False):
            dense = self.cross_attn_spread(x_flat,x_flat,x_flat,need_weights=False)[0]
            dense = self.norm_spread(x_flat+dense)
            dense = self.norm_spread2(dense+self.ffn_spread(dense))
            return x+0.5*dense.transpose(1,2).reshape(B,C,H,W)

        attn_out, _ = self.cross_attn_extract(
            query=queries, key=x_flat, value=x_flat
        )
        queries = self.norm_extract(queries + attn_out)

        ffn_out = self.ffn_extract(queries)
        queries = self.norm_extract2(queries + ffn_out)

        spread_out, _ = self.cross_attn_spread(
            query=x_flat, key=queries+self.feedback_tokens if hasattr(self,"feedback_tokens") else queries, value=queries
        )
        x_enhanced = self.norm_spread(x_flat + spread_out)

        ffn_out = self.ffn_spread(x_enhanced)
        x_enhanced = self.norm_spread2(x_enhanced + ffn_out)

        x_enhanced = x_enhanced.permute(0, 2, 1).view(B, C, H, W)
        out = x + self.alpha*x_enhanced
        return out

class QTRResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1,
                 num_queries=8, num_heads=4, *, variant="original", alpha=0.5, cbam=True):
        super(QTRResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = None

        attention = LearnableQueryAttention(out_channels, num_queries, num_heads, variant=variant, alpha=alpha)
        if cbam:
            self.lqsa = attention
            self.ca = ChannelAttention(out_channels)
            self.sa = SpatialAttention()
        else:
            self.attention = attention

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if hasattr(self, "lqsa"):
            out = self.ca(out) * out
            out = self.sa(out) * out
            out = self.lqsa(out)
        else:
            out = self.attention(out)

        out += residual
        out = self.relu(out)
        return out

class QTRNet(nn.Module):

    def __init__(self, in_channels=3, n_classes=1, is_deconv=True, is_batchnorm=True, *, num_queries=8, alpha=0.5, cbam=True, variant="original"):
        super().__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_channels
        self.is_batchnorm = is_batchnorm
        block = partial(QTRResidualBlock, num_queries=num_queries, alpha=alpha, cbam=cbam, variant=variant)
        filters = [8, 16, 32, 64, 128]

        self.conv1 = block(self.in_channels, filters[0])
        self.maxpool1 = nn.MaxPool2d(kernel_size=2)

        self.conv2 = block(filters[0], filters[1])
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)

        self.conv3 = block(filters[1], filters[2])
        self.maxpool3 = nn.MaxPool2d(kernel_size=2)

        self.conv4 = block(filters[2], filters[3])
        self.maxpool4 = nn.MaxPool2d(kernel_size=2)

        self.conv5 = block(filters[3], filters[4])
        if variant == "dense_conv5":
            self.conv5.lqsa.dense_control = True

        self.conv02 = block(filters[0] + filters[1], filters[1])
        self.conv03 = block(filters[1] + filters[2], filters[2])
        self.conv04 = block(filters[2] + filters[3], filters[3])
        self.conv05 = block(filters[3] + filters[4], filters[4])

        self.CatChannels = filters[0]
        self.CatBlocks = 5
        self.UpChannels = self.CatChannels * self.CatBlocks

        '''stage 4d'''
        self.h4_Cat_hd4_conv = nn.Conv2d(filters[3], self.CatChannels, 3, padding=1)
        self.h4_Cat_hd4_bn = nn.BatchNorm2d(self.CatChannels)
        self.h4_Cat_hd4_relu = nn.ReLU(inplace=True)

        self.hd5_UT_hd4 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.hd5_UT_hd4_conv = nn.Conv2d(filters[4], self.CatChannels, 3, padding=1)
        self.hd5_UT_hd4_bn = nn.BatchNorm2d(self.CatChannels)
        self.hd5_UT_hd4_relu = nn.ReLU(inplace=True)

        self.conv4d_1 = nn.Conv2d(self.UpChannels, self.UpChannels, 3, padding=1)
        self.bn4d_1 = nn.BatchNorm2d(self.UpChannels)
        self.relu4d_1 = nn.ReLU(inplace=True)

        '''stage 3d'''

        self.h3_Cat_hd3_conv = nn.Conv2d(filters[2], self.CatChannels, 3, padding=1)
        self.h3_Cat_hd3_bn = nn.BatchNorm2d(self.CatChannels)
        self.h3_Cat_hd3_relu = nn.ReLU(inplace=True)

        self.hd4_UT_hd3 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.hd4_UT_hd3_conv = nn.Conv2d(self.UpChannels, self.CatChannels, 3, padding=1)
        self.hd4_UT_hd3_bn = nn.BatchNorm2d(self.CatChannels)
        self.hd4_UT_hd3_relu = nn.ReLU(inplace=True)

        self.conv3d_1 = nn.Conv2d(self.UpChannels, self.UpChannels, 3, padding=1)
        self.bn3d_1 = nn.BatchNorm2d(self.UpChannels)
        self.relu3d_1 = nn.ReLU(inplace=True)

        '''stage 2d '''

        self.h2_Cat_hd2_conv = nn.Conv2d(filters[1], self.CatChannels, 3, padding=1)
        self.h2_Cat_hd2_bn = nn.BatchNorm2d(self.CatChannels)
        self.h2_Cat_hd2_relu = nn.ReLU(inplace=True)

        self.hd3_UT_hd2 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.hd3_UT_hd2_conv = nn.Conv2d(self.UpChannels, self.CatChannels, 3, padding=1)
        self.hd3_UT_hd2_bn = nn.BatchNorm2d(self.CatChannels)
        self.hd3_UT_hd2_relu = nn.ReLU(inplace=True)

        self.conv2d_1 = nn.Conv2d(self.UpChannels, self.UpChannels, 3, padding=1)
        self.bn2d_1 = nn.BatchNorm2d(self.UpChannels)
        self.relu2d_1 = nn.ReLU(inplace=True)

        '''stage 1d'''
        self.h1_Cat_hd1_conv = nn.Conv2d(filters[0], self.CatChannels, 3, padding=1)
        self.h1_Cat_hd1_bn = nn.BatchNorm2d(self.CatChannels)
        self.h1_Cat_hd1_relu = nn.ReLU(inplace=True)

        self.hd2_UT_hd1 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.hd2_UT_hd1_conv = nn.Conv2d(self.UpChannels, self.CatChannels, 3, padding=1)
        self.hd2_UT_hd1_bn = nn.BatchNorm2d(self.CatChannels)
        self.hd2_UT_hd1_relu = nn.ReLU(inplace=True)

        self.conv1d_1 = nn.Conv2d(self.UpChannels, self.UpChannels, 3, padding=1)
        self.bn1d_1 = nn.BatchNorm2d(self.UpChannels)
        self.relu1d_1 = nn.ReLU(inplace=True)

        self.upscore5 = nn.Upsample(scale_factor=16,mode='bilinear')
        self.upscore4 = nn.Upsample(scale_factor=8,mode='bilinear')
        self.upscore3 = nn.Upsample(scale_factor=4,mode='bilinear')
        self.upscore2 = nn.Upsample(scale_factor=2, mode='bilinear')

        self.outconv1 = nn.Conv2d(self.UpChannels, n_classes, 3, padding=1)
        self.outconv2 = nn.Conv2d(self.UpChannels, n_classes, 3, padding=1)
        self.outconv3 = nn.Conv2d(self.UpChannels, n_classes, 3, padding=1)
        self.outconv4 = nn.Conv2d(self.UpChannels, n_classes, 3, padding=1)
        self.outconv5 = nn.Conv2d(filters[4], n_classes, 3, padding=1)

        self.cat_attn = block(in_channels=int(self.UpChannels*(2/5)), out_channels=self.UpChannels)
        self.cat_attn1 = block(in_channels=int(self.UpChannels*(2/5)), out_channels=self.UpChannels)
        self.cat_attn2 = block(in_channels=int(self.UpChannels*(2/5)), out_channels=self.UpChannels)
        self.cat_attn3 = block(in_channels=int(self.UpChannels*(2/5)), out_channels=self.UpChannels)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')

    def forward(self, inputs):

        h1 = self.conv1(inputs)
        h2 = self.maxpool1(h1)
        h2 = self.conv2(h2)
        h3 = self.maxpool2(h2)
        h3 = self.conv3(h3)
        h4 = self.maxpool3(h3)
        h4 = self.conv4(h4)
        h5 = self.maxpool4(h4)
        hd5 = self.conv5(h5)

        h001=h1
        h02 = self.maxpool1(h1)
        h002=self.conv02(torch.cat((h02,h2),1))
        h03= self.maxpool1(h002)
        h003=self.conv03(torch.cat((h03,h3),1))
        h04 = self.maxpool1(h003)
        h004=self.conv04(torch.cat((h04,h4),1))
        h05=self.maxpool1(h004)
        h005 = self.conv05(torch.cat((h05,hd5),1))

        h4_Cat_hd4 = self.h4_Cat_hd4_relu(self.h4_Cat_hd4_bn(self.h4_Cat_hd4_conv(h004)))
        hd5_UT_hd4 = self.hd5_UT_hd4_relu(self.hd5_UT_hd4_bn(self.hd5_UT_hd4_conv(self.hd5_UT_hd4(h005))))
        hd4 = self.relu4d_1(self.bn4d_1(self.conv4d_1(
            self.cat_attn1(torch.cat(( h4_Cat_hd4, hd5_UT_hd4), 1)))))

        h3_Cat_hd3 = self.h3_Cat_hd3_relu(self.h3_Cat_hd3_bn(self.h3_Cat_hd3_conv(h003)))
        hd4_UT_hd3 = self.hd4_UT_hd3_relu(self.hd4_UT_hd3_bn(self.hd4_UT_hd3_conv(self.hd4_UT_hd3(hd4))))
        hd3 = self.relu3d_1(self.bn3d_1(self.conv3d_1(
            self.cat_attn2(torch.cat((h3_Cat_hd3, hd4_UT_hd3), 1)))))

        h2_Cat_hd2 = self.h2_Cat_hd2_relu(self.h2_Cat_hd2_bn(self.h2_Cat_hd2_conv(h002)))
        hd3_UT_hd2 = self.hd3_UT_hd2_relu(self.hd3_UT_hd2_bn(self.hd3_UT_hd2_conv(self.hd3_UT_hd2(hd3))))
        hd2 = self.relu2d_1(self.bn2d_1(self.conv2d_1(
            self.cat_attn3(torch.cat(( h2_Cat_hd2, hd3_UT_hd2), 1)))))

        h1_Cat_hd1 = self.h1_Cat_hd1_relu(self.h1_Cat_hd1_bn(self.h1_Cat_hd1_conv(h001)))
        hd2_UT_hd1 = self.hd2_UT_hd1_relu(self.hd2_UT_hd1_bn(self.hd2_UT_hd1_conv(self.hd2_UT_hd1(hd2))))
        hd1 = self.relu1d_1(self.bn1d_1(self.conv1d_1(
            self.cat_attn(torch.cat((h1_Cat_hd1, hd2_UT_hd1), 1)))))

        d5 = self.outconv5(h005)
        d5 = self.upscore5(d5)

        d4 = self.outconv4(hd4)
        d4 = self.upscore4(d4)

        d3 = self.outconv3(hd3)
        d3 = self.upscore3(d3)

        d2 = self.outconv2(hd2)
        d2 = self.upscore2(d2)

        d1 = self.outconv1(hd1)

        fused_feature = (d1+d2+d3+d4+d5)/5

        return [d5, d4, d3, d2, d1, fused_feature]
