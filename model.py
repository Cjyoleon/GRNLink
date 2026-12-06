"""
model.py — GRNLink model architecture.

GAT-based encoder with JKO aggregation and dual-role prediction head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """GAT attention layer."""
    def __init__(self, input_dim, output_dim, alpha=0.2, bias=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha

        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.weight_interact = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.a = nn.Parameter(torch.zeros(size=(2 * output_dim, 1)))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_interact.data, gain=1.414)
        if self.bias is not None:
            self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def _prepare_attentional_mechanism_input(self, x):
        Wh1 = torch.matmul(x, self.a[:self.output_dim, :])
        Wh2 = torch.matmul(x, self.a[self.output_dim:, :])
        e = F.leaky_relu(Wh1 + Wh2.T, negative_slope=self.alpha)
        return e

    def forward(self, x, adj):
        h = torch.matmul(x, self.weight)
        e = self._prepare_attentional_mechanism_input(h)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj.to_dense() > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)

        attention = F.dropout(attention, training=self.training)
        h_pass = torch.matmul(attention, h)

        output_data = F.leaky_relu(h_pass, negative_slope=self.alpha)
        output_data = F.normalize(output_data, p=2, dim=1)

        if self.bias is not None:
            output_data = output_data + self.bias

        return output_data


class GRNLink(nn.Module):
    """
    GRNLink: Gene Regulatory Network Link Prediction via Graph Neural Networks.

    Architecture:
        - 2-layer GAT encoder
        - JKO (Just Keep One) aggregation: concat(H1, H2)
        - Dual-role prediction head: separate MLPs for regulator and target embeddings
    """
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, hidden3_dim, output_dim,
                 num_head1, num_head2, alpha, device, type='dot', reduction='mean',
                 jko_mode='concat', dual_head=True):
        super().__init__()
        self.num_head1 = num_head1
        self.num_head2 = num_head2
        self.device = device
        self.alpha = alpha
        self.type = type
        self.reduction = reduction
        self.jko_mode = jko_mode
        self.dual_head = dual_head

        if self.reduction == 'mean':
            self.hidden1_dim = hidden1_dim
            self.hidden2_dim = hidden2_dim
        elif self.reduction == 'concate':
            self.hidden1_dim = num_head1 * hidden1_dim
            self.hidden2_dim = num_head2 * hidden2_dim

        # GAT layers
        self.ConvLayer1 = [AttentionLayer(input_dim, hidden1_dim, alpha) for _ in range(num_head1)]
        for i, attention in enumerate(self.ConvLayer1):
            self.add_module('ConvLayer1_AttentionHead{}'.format(i), attention)

        self.ConvLayer2 = [AttentionLayer(self.hidden1_dim, hidden2_dim, alpha) for _ in range(num_head2)]
        for i, attention in enumerate(self.ConvLayer2):
            self.add_module('ConvLayer2_AttentionHead{}'.format(i), attention)

        # JKO aggregation dimension
        if self.jko_mode == 'concat':
            jko_dim = self.hidden1_dim + self.hidden2_dim
        else:
            jko_dim = self.hidden2_dim

        # Dual-role MLP head
        if self.dual_head:
            self.reg_linear1 = nn.Linear(jko_dim, hidden3_dim)
            self.target_linear1 = nn.Linear(jko_dim, hidden3_dim)
            self.reg_linear2 = nn.Linear(hidden3_dim, output_dim)
            self.target_linear2 = nn.Linear(hidden3_dim, output_dim)
        else:
            self.shared_linear1 = nn.Linear(jko_dim, hidden3_dim)
            self.shared_linear2 = nn.Linear(hidden3_dim, output_dim)

        if self.type == 'MLP':
            self.linear = nn.Linear(2 * output_dim, 2)

        self.reset_parameters()

    def reset_parameters(self):
        for attention in self.ConvLayer1:
            attention.reset_parameters()
        for attention in self.ConvLayer2:
            attention.reset_parameters()
        if self.dual_head:
            nn.init.xavier_uniform_(self.reg_linear1.weight, gain=1.414)
            nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
            nn.init.xavier_uniform_(self.reg_linear2.weight, gain=1.414)
            nn.init.xavier_uniform_(self.target_linear2.weight, gain=1.414)
        else:
            nn.init.xavier_uniform_(self.shared_linear1.weight, gain=1.414)
            nn.init.xavier_uniform_(self.shared_linear2.weight, gain=1.414)

    def encode(self, x, adj):
        if self.reduction == 'concate':
            H1 = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
            H1 = F.elu(H1)
        elif self.reduction == 'mean':
            H1 = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
            H1 = F.elu(H1)
        else:
            raise TypeError(f'Unknown reduction: {self.reduction}')

        H2_raw = torch.mean(torch.stack([att(H1, adj) for att in self.ConvLayer2]), dim=0)
        return H1, H2_raw

    def decode(self, reg_embed, target_embed):
        if self.type == 'dot':
            prob = torch.mul(reg_embed, target_embed)
            prob = torch.sum(prob, dim=1).view(-1, 1)
            return prob
        elif self.type == 'cosine':
            prob = torch.cosine_similarity(reg_embed, target_embed, dim=1).view(-1, 1)
            return prob
        elif self.type == 'MLP':
            h = torch.cat([reg_embed, target_embed], dim=1)
            prob = self.linear(h)
            return prob
        else:
            raise TypeError(f'{self.type} is not available')

    def forward(self, x, adj, train_sample):
        H1, H2_raw = self.encode(x, adj)

        H2 = F.leaky_relu(H2_raw, negative_slope=self.alpha)
        H2 = F.normalize(H2, p=2, dim=1)

        # JKO aggregation
        if self.jko_mode == 'concat':
            embed = torch.cat([H1, H2], dim=1)
        else:
            embed = H2

        # Dual-role prediction head
        if self.dual_head:
            reg_embed = self.reg_linear1(embed)
            reg_embed = F.leaky_relu(reg_embed)
            reg_embed = F.dropout(reg_embed, p=0.01)
            reg_embed = self.reg_linear2(reg_embed)
            reg_embed = F.leaky_relu(reg_embed)

            target_embed = self.target_linear1(embed)
            target_embed = F.leaky_relu(target_embed)
            target_embed = F.dropout(target_embed, p=0.01)
            target_embed = self.target_linear2(target_embed)
            target_embed = F.leaky_relu(target_embed)
        else:
            reg_embed = self.shared_linear1(embed)
            reg_embed = F.leaky_relu(reg_embed)
            reg_embed = F.dropout(reg_embed, p=0.01)
            reg_embed = self.shared_linear2(reg_embed)
            reg_embed = F.leaky_relu(reg_embed)
            target_embed = reg_embed

        self.reg_output = reg_embed
        self.target_output = target_embed

        train_reg = reg_embed[train_sample[:, 0]]
        train_target = target_embed[train_sample[:, 1]]
        pred = self.decode(train_reg, train_target)

        return embed, reg_embed, target_embed, pred

    def get_embedding(self):
        return self.reg_output, self.target_output