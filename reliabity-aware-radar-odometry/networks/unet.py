import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.layers import DoubleConv, OutConv, Down, Up, CBAMLayer, CAFM,AgentAttention,MSCFE
from utils.utils import get_indices

class UNet(nn.Module):
    """ The UNet network, code from: https://github.com/milesial/Pytorch-UNet/blob/master/unet/unet_model.py """
    def __init__(self, config):
        super().__init__()
        bilinear = config['networks']['unet']['bilinear']
        first_feature_dimension = config['networks']['unet']['first_feature_dimension']
        self.score_sigmoid = config['networks']['unet']['score_sigmoid']
        self.window_size = config['window_size']
        # check for steam 2x2 weight matrix setting
        outc_score_dim = 1
        if 'weight_matrix' in config['steam']:
            outc_score_dim = 3 if config['steam']['weight_matrix'] is True else 1
        # down
        input_channels = 1
        self.intro = nn.Conv2d(in_channels=1, out_channels=first_feature_dimension, kernel_size=3, padding=1, stride=1,
                               groups=1,
                               bias=True)
        # self.inc = DoubleConv(input_channels, first_feature_dimension)
        self.inc = nn.Sequential(
            nn.Conv2d(input_channels, first_feature_dimension, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(first_feature_dimension),
            nn.ReLU(inplace=True),
            nn.Conv2d(first_feature_dimension, first_feature_dimension, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(first_feature_dimension),
            nn.ReLU(inplace=True)
        )
        self.down1 = Down(first_feature_dimension, first_feature_dimension * 2)
        self.down2 = Down(first_feature_dimension * 2, first_feature_dimension * 4)
        self.down3 = Down(first_feature_dimension * 4, first_feature_dimension * 8)
        self.down4 = Down(first_feature_dimension * 8, first_feature_dimension * 16)

        self.up1_pts = Up(first_feature_dimension * (16 + 8), first_feature_dimension * 8, bilinear)
        self.up2_pts = Up(first_feature_dimension * (8 + 4), first_feature_dimension * 4, bilinear)
        self.up3_pts = Up(first_feature_dimension * (4 + 2), first_feature_dimension * 2, bilinear)
        self.up4_pts = Up(first_feature_dimension * (2 + 1), first_feature_dimension * 1, bilinear)
        self.outc_pts = OutConv(first_feature_dimension, 1)

        self.up1_score = Up(first_feature_dimension * (16 + 8), first_feature_dimension * 8, bilinear)
        self.up2_score = Up(first_feature_dimension * (8 + 4), first_feature_dimension * 4, bilinear)
        self.up3_score = Up(first_feature_dimension * (4 + 2), first_feature_dimension * 2, bilinear)
        self.up4_score = Up(first_feature_dimension * (2 + 1), first_feature_dimension * 1, bilinear)
        self.outc_score = OutConv(first_feature_dimension, outc_score_dim)
        self.sigmoid = nn.Sigmoid()

        self.atten = AgentAttention(dim=first_feature_dimension*16,num_patches=config["cart_pixel_width"]*config["cart_pixel_width"]//256)
        self.sca = CBAMLayer(first_feature_dimension * (1 + 2 + 4 + 8 + 16))
        self.mscfe = MSCFE(first_feature_dimension * (1 + 2 + 4 + 8 + 16))
        self.cafm = CAFM()

    def forward(self, x):
        """ A U-Net style network is used to output dense detector scores, weight scores, and
            a descriptor map with the same spatial dimensions as the input.
        Args:
            x (torch.tensor): (b*w,1,H,W) input 2D data
        Returns:
            detector_scores (torch.tensor): (b*w,1,H,W)
            weight_scores (torch.tensor): (b*w,S,H,W)
            descriptors (torch.tensor): (b*w,C,H,W)
        """
        BW, c, height, width = x.size()
        # x1 = self.intro(x)
        x1 = self.inc(x)
        # x1 = self.testinc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)


        x4_up_pts = self.up1_pts(x5, x4)
        x3_up_pts = self.up2_pts(x4_up_pts, x3)
        x2_up_pts = self.up3_pts(x3_up_pts, x2)
        x1_up_pts = self.up4_pts(x2_up_pts, x1)
        detector_scores = self.outc_pts(x1_up_pts) # TODO ok

        batch_size = int(BW / self.window_size)
        # src, desc = get_indices(batch_size, self.window_size)
        # src_feature = x5[src]
        # desc_feature = x5[desc]
        # ca_src, ca_desc = self.cafm(src_feature, desc_feature)
        # x_ca = torch.cat((ca_src, ca_desc), dim=0)
        x5_atten = self.atten(x5,height // 16,width // 16)
        x4_up_score = self.up1_score(x5_atten, x4)
        x3_up_score = self.up2_score(x4_up_score, x3)
        x2_up_score = self.up3_score(x3_up_score, x2)
        x1_up_score = self.up4_score(x2_up_score, x1)
        weight_scores = self.outc_score(x1_up_score) # TODO agent attention ok
        if self.score_sigmoid:
            weight_scores = self.sigmoid(weight_scores)

        # Resize outputs of downsampling layers to the size of the original
        # image. Features are interpolated using bilinear interpolation to
        # get gradients for back-prop. Concatenate along the feature channel
        # to get pixel-wise descriptors of size Bx248xHxW
        f1 = F.interpolate(x1, size=(height, width), mode='bilinear')
        f2 = F.interpolate(x2, size=(height, width), mode='bilinear')
        f3 = F.interpolate(x3, size=(height, width), mode='bilinear')
        f4 = F.interpolate(x4, size=(height, width), mode='bilinear')
        f5 = F.interpolate(x5, size=(height, width), mode='bilinear')

        feature_list = [f1, f2, f3, f4, f5]  #TODO add CA + SA ok
        descriptors = self.mscfe(torch.cat(feature_list, dim=1))

        return detector_scores, weight_scores, descriptors
