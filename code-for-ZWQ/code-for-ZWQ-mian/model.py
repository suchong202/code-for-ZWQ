import torch
import torch.nn as nn

class LinReLU(nn.Module):
    def __init__(self, in_features, out_features):
        super(LinReLU, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, inputs):
        return torch.relu(self.linear(inputs))

class SingleFeatureTemporalAttention(nn.Module):
    def __init__(self, d_model=16, nhead=4):
        super(SingleFeatureTemporalAttention, self).__init__()
        self.proj_in = nn.Linear(1, d_model)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead)
        self.proj_out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.proj_in(x)

        h_t = h.transpose(0, 1)
        attn_out_t, _ = self.self_attn(h_t, h_t, h_t)
        attn_out = attn_out_t.transpose(0, 1)

        out = self.proj_out(attn_out)
        return residual + out

class FeatureNN(torch.nn.Module):
    def __init__(self, input_shape, num_units, dropout, hidden_sizes=[64, 32]):
        super(FeatureNN, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        layers = []
        layers.append(LinReLU(in_features=input_shape, out_features=num_units))

        all_hidden_sizes = [num_units] + hidden_sizes
        for i in range(len(all_hidden_sizes) - 1):
            layers.append(nn.Linear(all_hidden_sizes[i], all_hidden_sizes[i + 1]))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(in_features=all_hidden_sizes[-1], out_features=1, bias=False))
        self.model = nn.ModuleList(layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, T = inputs.shape
        x = inputs.contiguous().view(batch_size * T, 1)

        for layer in self.model:
            if isinstance(layer, nn.Linear):
                x = self.dropout(layer(x))
            else:
                x = layer(x)

        return x.view(batch_size, T, 1)

class MultiFeatureNN(torch.nn.Module):
    def __init__(self, input_shape, num_units, num_subnets, dropout, hidden_sizes=[64, 32]):
        super(MultiFeatureNN, self).__init__()
        self.temporal_attn = SingleFeatureTemporalAttention(d_model=16, nhead=4)

        subnets = [
            FeatureNN(input_shape, num_units, dropout, hidden_sizes)
            for _ in range(num_subnets)
        ]
        self.feature_nns = nn.ModuleList(subnets)
        self.w_reg = nn.Linear(num_subnets, 1, bias=False)

    def forward(self, inputs: torch.Tensor):
        x = inputs.unsqueeze(-1)
        x_enhanced = self.temporal_attn(x)
        x_flat = x_enhanced.squeeze(-1)

        individual_outputs = [fnn(x_flat) for fnn in self.feature_nns]
        stacked_hidden = torch.cat(individual_outputs, dim=-1)
        reg_contribution = self.w_reg(stacked_hidden)

        return reg_contribution, stacked_hidden

class CascadedAcupunctureNAM(torch.nn.Module):
    def __init__(self, num_inputs=6, num_units=[64] * 6, num_subnets=2, num_classes=4, hidden_sizes=[64, 32],
                 dropout=0.3, d_cross=64):
        super(CascadedAcupunctureNAM, self).__init__()
        self.num_inputs = num_inputs

        self.feature_nns = nn.ModuleList([
            MultiFeatureNN(1, num_units[i], num_subnets, dropout, hidden_sizes)
            for i in range(num_inputs)
        ])
        self._bias_reg = nn.Parameter(torch.zeros(1))

        total_hidden_dim = num_inputs * num_subnets
        self.q_proj = nn.Linear(1, d_cross)
        self.k_proj = nn.Linear(total_hidden_dim, d_cross)
        self.v_proj = nn.Linear(total_hidden_dim, d_cross)

        self.cross_attn = nn.MultiheadAttention(embed_dim=d_cross, num_heads=4)
        self.classifier = nn.Linear(d_cross, num_classes)

    def forward(self, inputs: torch.Tensor):
        reg_contributions, hidden_states = [], []
        for i in range(self.num_inputs):
            reg_out, hidden = self.feature_nns[i](inputs[:, :, i])
            reg_contributions.append(reg_out)
            hidden_states.append(hidden)

        Y_sub = torch.sum(torch.cat(reg_contributions, dim=-1), dim=-1, keepdim=True) + self._bias_reg
        H_above = torch.cat(hidden_states, dim=-1)

        Q = self.q_proj(Y_sub)
        K = self.k_proj(H_above)
        V = self.v_proj(H_above)

        Q_t = Q.transpose(0, 1)
        K_t = K.transpose(0, 1)
        V_t = V.transpose(0, 1)

        H_fused_t, _ = self.cross_attn(Q_t, K_t, V_t)
        H_fused = H_fused_t.transpose(0, 1)

        H_pooled = H_fused.mean(dim=1)
        logits = self.classifier(H_pooled)

        return Y_sub, logits