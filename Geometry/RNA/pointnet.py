"""PointNet feature transform and segmentation head from the RNA practical."""

import torch
from torch import nn


class FeatTransform(nn.Module):
    def __init__(
        self, inp_dim=3, hidden_dims1=(64, 128, 1024), hidden_dims2=(512, 256), use_bn=True
    ):
        """
        inp_dim : int - dimension d of the input
        hidden_dims1 : list - hidden layers (including d_out) of the first MLP block (defined with nn.Conv1d...)
        hidden_dims2 : list - hidden layers (without d_out) of the second MLP block
        use_bn       : bool - whether to use batchnorm
        """
        super().__init__()

        self.inp_dim = inp_dim
        self.use_bn = use_bn
        self.hidden_dims1 = hidden_dims1
        self.hidden_dims2 = hidden_dims2

        dim = inp_dim
        layers1 = []

        for h in hidden_dims1:
            layers1.append(torch.nn.Conv1d(dim, out_channels=h, kernel_size=1))
            if use_bn:
                layers1.append(nn.BatchNorm1d(h))

            layers1.append(nn.ReLU())
            dim = h

        self.mlp1 = nn.Sequential(*layers1)

        layers2 = []
        dim = hidden_dims1[-1]

        for h in hidden_dims2:
            layers2.append(nn.Linear(in_features=dim, out_features=h))
            if use_bn:
                layers2.append(nn.BatchNorm1d(num_features=h))

            layers2.append(nn.ReLU())
            dim = h

        layers2.append(nn.Linear(dim, inp_dim * inp_dim))
        self.mlp2 = nn.Sequential(*layers2)

    def forward(self, x):
        """
        x : (B, d, n) - This is standard shape for convolution inputs

        Output
        ------------
        (B, d , d) : output T defined as I + NET(x) for stability
        """
        B, _, _ = x.size()

        x = self.mlp1(x)
        x = torch.max(x, dim=2).values

        x = self.mlp2(x)

        T = x.view(B, self.inp_dim, self.inp_dim)
        identity = torch.eye(self.inp_dim, device=T.device).unsqueeze(0)
        return T + identity


class PointNetSeg(nn.Module):
    def __init__(
        self,
        n_cls,
        inp_dim=3,
        seg_hidden_dims=(512, 256, 128),
        mlp2_hidden_dims=(64, 128, 1024),
        transf_hidden_dims1=(64, 128, 1024),
        transf_hidden_dims2=(512, 256),
        use_bn=True,
    ):
        super().__init__()

        self.use_bn = use_bn
        self.inp_dim = inp_dim
        self.n_cls = n_cls

        self.feature_transformer_1 = FeatTransform(
            inp_dim=inp_dim,
            hidden_dims1=transf_hidden_dims1,
            hidden_dims2=transf_hidden_dims2,
            use_bn=use_bn,
        )
        self.feature_transformer_2 = FeatTransform(
            inp_dim=mlp2_hidden_dims[1],
            hidden_dims1=transf_hidden_dims1,
            hidden_dims2=transf_hidden_dims2,
            use_bn=use_bn,
        )

        self.mlp1 = self._make_mlp([inp_dim, 64, 128], use_bn)

        self.mlp2 = self._make_mlp([128, 1024], use_bn)

        seg_in_dim = 1024 + 128
        seg_layers = []
        last_dim = seg_in_dim

        for h in seg_hidden_dims:
            seg_layers.append(nn.Conv1d(last_dim, h, 1))
            if use_bn:
                seg_layers.append(nn.BatchNorm1d(h))
            seg_layers.append(nn.ReLU())
            last_dim = h

        seg_layers.append(nn.Conv1d(last_dim, n_cls, 1))
        self.seg_mlp = nn.Sequential(*seg_layers)

    def _make_mlp(self, dims, use_bn):
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Conv1d(dims[i], dims[i + 1], 1))
            if use_bn:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, x):
        """
        x: (B, n, d) input points
        returns:
            out: (B, n, n_cls) per-point class scores
            T_feat: (B, latent_dim1, latent_dim1) feature transform matrix
        """
        _, N, _ = x.size()
        x = x.transpose(2, 1)

        T = self.feature_transformer_1(x)
        x = torch.bmm(T, x)

        x = self.mlp1(x)

        T_feat = self.feature_transformer_2(x)
        x_feat = torch.bmm(T_feat, x)

        x = self.mlp2(x_feat)

        global_feature = torch.max(x, 2, keepdim=True)[0]

        global_feature_expanded = global_feature.repeat(1, 1, N)

        concat_feature = torch.cat([x_feat, global_feature_expanded], dim=1)

        out = self.seg_mlp(concat_feature)
        out = out.transpose(2, 1).contiguous()

        return out, T_feat
