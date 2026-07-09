# from sqlalchemy import true
import torch
import torch.nn as nn
from torch.nn import functional as F
from model.pytorch.cell import DCGRUCell
import numpy as np
from entmax import sparsemax, entmax15, entmax_bisect
from lib import utils
import time
from . import kan

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#下面这个是检查的，会删掉
DEBUG_NAN = True

# def chk(name, t):
#     if not DEBUG_NAN:
#         return
#     if t is None:
#         print(f"[CHK] {name}: None")
#         return
#     with torch.no_grad():
#         finite = torch.isfinite(t)
#         if not finite.all():
#             print(f"\n[CHK FAIL] {name}")
#             print("shape:", tuple(t.shape), "dtype:", t.dtype)
#             print("nan:", torch.isnan(t).sum().item(), "inf:", torch.isinf(t).sum().item())
#             good = t[finite]
#             if good.numel() > 0:
#                 g = good.float()
#                 print("finite min/max/mean:", g.min().item(), g.max().item(), g.mean().item())
#             raise RuntimeError(f"NaN/Inf found at {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cosine_similarity_torch(x1, x2=None, eps=1e-8):
    x2 = x1 if x2 is None else x2
    w1 = x1.norm(p=2, dim=1, keepdim=True)
    w2 = w1 if x2 is x1 else x2.norm(p=2, dim=1, keepdim=True)
    return torch.mm(x1, x2.t()) / (w1 * w2.t()).clamp(min=eps)


def softmax_adj_unity(x):
    x = F.softmax(x / 0.5, dim=-1)
    shape = x.size()
    _, k = x.data.max(-1)
    y_hard = torch.zeros(*shape).to(device)
    y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
    y = torch.autograd.Variable(y_hard - x.data) + x
    # y = y_hard - x.data + x
    return y


def entmax_adj(x):
    alpha = torch.tensor(1.30, requires_grad=True).to(device)
    x = entmax_bisect(x, alpha)
    shape = x.size()
    _, k = x.data.max(-1)
    y_hard = torch.zeros(*shape).to(device)
    y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
    y = torch.autograd.Variable(y_hard - x.data) + x
    return y


class Seq2SeqAttrs:
    def __init__(self, **model_kwargs):
        # self.adj_mx = adj_mx
        self.max_diffusion_step = int(model_kwargs.get('max_diffusion_step', 2))
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.filter_type = model_kwargs.get('filter_type', 'laplacian')
        self.num_nodes = int(model_kwargs.get('num_nodes', 1))
        self.num_rnn_layers = int(model_kwargs.get('num_rnn_layers', 1))
        self.rnn_units = int(model_kwargs.get('rnn_units'))
        self.hidden_state_size = self.num_nodes * self.rnn_units
        self.threshold = model_kwargs.get('threshold', 0.5)


class EncoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.seq_len = int(model_kwargs.get('seq_len'))  # for the encoder
        self.dcgru_layers = nn.ModuleList(
            [DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                       filter_type=self.filter_type) for _ in range(self.num_rnn_layers)])

    def forward(self, inputs, adj, node_index, hidden_state=None):
        """
        Encoder forward pass.
        :param inputs: shape (batch_size, self.num_nodes * self.input_dim)
        :param hidden_state: (num_layers, batch_size, self.hidden_state_size)
               optional, zeros if not provided
        :return: output: # shape (batch_size, self.hidden_state_size)
                 hidden_state # shape (num_layers, batch_size, self.hidden_state_size)
                 (lower indices mean lower layers)
        """
        batch_size, _ = inputs.size()
        if hidden_state is None:
            hidden_state = torch.zeros((self.num_rnn_layers, batch_size, self.hidden_state_size),
                                       device=device)
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num], adj, node_index)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state

        return output, torch.stack(hidden_states)  # runs in O(num_layers) so not too slow


class DecoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, **model_kwargs):
        # super().__init__(is_training, adj_mx, **model_kwargs)
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.output_dim = int(model_kwargs.get('output_dim', 1))
        self.horizon = int(model_kwargs.get('horizon', 1))  # for the decoder
        self.decoder_type = model_kwargs.get('decoder')
        if self.decoder_type == 'GRU':
            self.projection_layer = nn.Linear(self.rnn_units, self.output_dim)
        # elif self.decoder_type == 'KAN':
        #     self.self.projection_layer = nn.Linear(self.rnn_units, self.output_dim)
        else:
            self.projection_layer = nn.Linear(self.rnn_units, 12)  # 12 is the forecasting length here
        self.dcgru_layers = nn.ModuleList(
            [DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                       filter_type=self.filter_type) for _ in range(self.num_rnn_layers)])

    def forward(self, inputs, adj, node_index, hidden_state=None):
        """
        :param inputs: shape (batch_size, self.num_nodes * self.output_dim)
        :param hidden_state: (num_layers, batch_size, self.hidden_state_size)
               optional, zeros if not provided
        :return: output: # shape (batch_size, self.num_nodes * self.output_dim)
                 hidden_state # shape (num_layers, batch_size, self.hidden_state_size)
                 (lower indices mean lower layers)
        """
        batch_size, _ = inputs.size()
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num], adj, node_index)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state
        # print('output shape from DecoderModel before projection', output.shape)
        projected = self.projection_layer(output.view(-1, self.rnn_units))
        if self.decoder_type == 'GRU':
            output = projected.view(-1, self.num_nodes * self.output_dim)
        else:
            # print('the output size is: ', output.shape)
            output = projected.view(batch_size, self.num_nodes * self.output_dim, 12)
            # 12 is the forecasting length here
            output = torch.transpose(output, 0, 2)
            output = torch.transpose(output, 1, 2)

        return output, torch.stack(hidden_states)


class ATTenModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, **model_kwargs):
        # super().__init__(is_training, adj_mx, **model_kwargs)
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.embedding_dim = 100
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)
        self.fc2 = torch.nn.Linear(2, 1)

    def forward(self, x):
        x = torch.relu(self.fc_out(x))
        x = self.fc_cat(x)
        adj = entmax_adj(x)
        # np.savez('adj_aft', adj = adj.cpu().detach().numpy())
        # print('adj shape is: ', adj.shape)
        adj = self.fc2(adj)

        return adj


class SAGDFNModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, logger, **model_kwargs):
        super().__init__()
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.encoder_model = EncoderModel(**model_kwargs)
        self.decoder_model = DecoderModel(**model_kwargs)
        self.decoder_type = model_kwargs.get('decoder')
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.use_curriculum_learning = bool(model_kwargs.get('use_curriculum_learning', False))
        self._logger = logger
        self.num_heads = 4
        self.att_block = [ATTenModel(**model_kwargs) for _ in range(self.num_heads)]
        self.att_fc = torch.nn.Linear(self.num_heads, 1)
        self.att_block = nn.ModuleList(self.att_block)
        self.embedding_dim = 100  # precise embedding dimension used in graph learning process
        self.emb_dim = model_kwargs.get('emb_dim')  # randomly initial embedding dimension
        self.hidden_drop = torch.nn.Dropout(0.2)
        if self.emb_dim == 200:
            self.fc3 = torch.nn.Linear(self.emb_dim, self.embedding_dim)
            self.fc4 = torch.nn.Linear(2, 1)
        else:
            self.fc3 = torch.nn.Linear(self.emb_dim, 1000)
            self.fc4 = torch.nn.Linear(1000, 500)
            self.fc5 = torch.nn.Linear(500, self.embedding_dim)

        self.bn3 = torch.nn.BatchNorm1d(self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)
        self.sigmoid = nn.Sigmoid()

        # For sparse implementation
        self.node_lib = torch.ones(self.num_nodes)
        self.neigb = 100
        self.sub = 20
        # cpu
        # self.node_index = torch.multinomial(self.node_lib , self.num_nodes*self.neigb, replacement = True)
        # self.node_index = torch.reshape(self.node_index, (self.num_nodes, self.neigb))
        # gpu
        self.node_index = torch.multinomial(self.node_lib, self.num_nodes * self.neigb, replacement=True).to(device)
        self.node_index = torch.reshape(self.node_index, (self.num_nodes, self.neigb))

        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.seq_len = int(model_kwargs.get('seq_len'))
        self.horizon = int(model_kwargs.get('horizon'))
        self.output_dim = int(model_kwargs.get('output_dim'))

        # KAN modes:
        # - none: use the DCGRU/SAGDFN decoder only.
        # - parallel: keep the original input-to-horizon KAN branch and fuse it with decoder output.
        # - decoder_residual: use KAN as a nonlinear residual head over decoder hidden states.
        self.kan_mode = model_kwargs.get('kan_mode', 'parallel')
        if self.kan_mode not in {'none', 'parallel', 'decoder_residual'}:
            raise ValueError("kan_mode must be one of: none, parallel, decoder_residual")
        if self.kan_mode == 'decoder_residual' and self.decoder_type != 'GRU':
            raise ValueError("decoder_residual KAN mode requires decoder: GRU")

        self.layers_hidden = model_kwargs.get('layers_hidden')
        self.kan_model = kan.KAN(self.layers_hidden) if self.kan_mode == 'parallel' else None

        kan_decoder_layers = model_kwargs.get(
            'kan_decoder_layers',
            [self.rnn_units, self.rnn_units * 2, self.output_dim]
        )
        if kan_decoder_layers[0] != self.rnn_units or kan_decoder_layers[-1] != self.output_dim:
            raise ValueError("kan_decoder_layers must start with rnn_units and end with output_dim")
        self.kan_decoder_model = (
            kan.KAN(kan_decoder_layers)
            if self.kan_mode == 'decoder_residual' and self.decoder_type == 'GRU'
            else None
        )
        kan_decoder_gate_init = float(model_kwargs.get('kan_decoder_gate_init', -2.1972))
        self.kan_decoder_gate = nn.Parameter(
            torch.full((self.horizon,), kan_decoder_gate_init),
            requires_grad=self.kan_mode == 'decoder_residual'
        )

        # 定义一个可学习的参数，不需要指定维度，只是一个标量
        # requires_grad=True 保证它会随反向传播更新
        # 修改前：
        # self.fusion_weight = nn.Parameter(torch.zeros(1), requires_grad=True)
        # self.fusion_weight = nn.Parameter(torch.tensor([-2.1972]),requires_grad=True)  #这样初始值为 0.1
        # 修改后：
        # 初始化为长度为 12 的向量（假设 horizon 是 12）
        self.fusion_weight = nn.Parameter(torch.zeros(self.horizon), requires_grad=False)

    def _compute_sampling_threshold(self, batches_seen):
        return self.cl_decay_steps / (
                self.cl_decay_steps + np.exp(batches_seen / self.cl_decay_steps))

    def encoder(self, inputs, adj, node_index):
        """
        Encoder forward pass
        :param inputs: shape (seq_len, batch_size, num_sensor * input_dim)
        :return: encoder_hidden_state: (num_layers, batch_size, self.hidden_state_size)
        """
        encoder_hidden_state = None
        for t in range(self.encoder_model.seq_len):
            _, encoder_hidden_state = self.encoder_model(inputs[t], adj, node_index, encoder_hidden_state)
            # print('encoder model shape from cell, ', encoder_hidden_state.shape)
        return encoder_hidden_state

    def decoder(self, encoder_hidden_state, adj, node_index, labels=None, batches_seen=None):
        """
        Decoder forward pass
        :param encoder_hidden_state: (num_layers, batch_size, self.hidden_state_size)
        :param labels: (self.horizon, batch_size, self.num_nodes * self.output_dim) [optional, not exist for inference]
        :param batches_seen: global step [optional, not exist for inference]
        :return: output: (self.horizon, batch_size, self.num_nodes * self.output_dim)
        """
        batch_size = encoder_hidden_state.size(1)
        go_symbol = torch.zeros((batch_size, self.num_nodes * self.decoder_model.output_dim),
                                device=device)
        decoder_hidden_state = encoder_hidden_state
        decoder_input = go_symbol

        outputs = []
        if self.decoder_type == 'GRU':
            for t in range(self.decoder_model.horizon):
                decoder_output, decoder_hidden_state = self.decoder_model(decoder_input, adj, node_index,
                                                                          decoder_hidden_state)
                if self.kan_mode == 'decoder_residual':
                    decoder_output = self._apply_kan_decoder_residual(decoder_output, decoder_hidden_state, t)
                decoder_input = decoder_output
                outputs.append(decoder_output)
                if self.training and self.use_curriculum_learning:
                    c = np.random.uniform(0, 1)
                    if c < self._compute_sampling_threshold(batches_seen):
                        decoder_input = labels[t]
            outputs = torch.stack(outputs)
            return outputs
        else:
            decoder_output, decoder_hidden_state = self.decoder_model(decoder_input, adj, node_index,
                                                                      decoder_hidden_state)
            return decoder_output

    def _apply_kan_decoder_residual(self, decoder_output, decoder_hidden_state, step_idx):
        batch_size = decoder_output.size(0)
        hidden_per_node = decoder_hidden_state[-1].view(batch_size, self.num_nodes, self.rnn_units)
        kan_delta = self.kan_decoder_model(hidden_per_node)
        kan_delta = kan_delta.reshape(batch_size, self.num_nodes * self.output_dim)
        gate = torch.sigmoid(self.kan_decoder_gate[step_idx])
        return decoder_output + gate * kan_delta

    def filter_neigb(self, x, node_index, sub):
        senders = []
        # start_time = time.time()
        # print("node_index shape:", node_index.shape)
        for t in range(x.size(0)):
            senders.append(x[node_index[t, :], :])
        # end_time1 = time.time()
        # print('Time to build sender for comparison is: ', end_time1 - start_time)
        senders = torch.stack(senders)  # senders shape:(N, k, d)
        x_copy = x.clone().detach()  # 复制 x 并扩展维度，使其形状变为 (1918, 1, d
        x_copy = torch.unsqueeze(x_copy, 1)
        difference = (senders - x_copy) * (senders - x_copy)  # 计算每个节点与其邻居节点之间的特征差异（欧氏距离的平方）。
        difference = torch.sum(difference, 2)  # 对差异进行求和，得到形状为 (1918, k) 的张量 difference
        sorted_node, indices = torch.sort(difference)  # 对 difference 进行排序，得到排序后的差异值 sorted_node 和对应的索引 indices。
        del senders, x_copy, sorted_node, difference
        new_node_index = []
        # start_time = time.time()
        for t in range(x.size(0)):
            new_node_index.append(node_index[t, indices[t, :-sub]])  # indices是排序后的索引 留下前neigb-sub个索引
        new_node_index = torch.stack(new_node_index)  # Tensor:(1918,80)  从list合并成张量tensor

        # count the top K elements in the new node index
        unique, counts = torch.unique(new_node_index, return_counts=True)  # unique是去重后的张量，counts是对应的个数
        sorted, indices = torch.sort(counts, descending=True)
        # sorted是counts排序后的结果，indices是unique排序后的结果
        # unique torch.Size([1918])  其实就是1918个节点
        new_node_index = torch.gather(unique, 0, indices)[:self.neigb - sub]  # 选择前neigb-sub个邻居，也就是100-20=80个
        # 根据 indices 中的索引值，从 unique 中提取对应的元素。 0 表示在第 0 维度上进行操作
        # torch.Size([80])
        new_node_index = torch.unsqueeze(new_node_index, 0)  # 在 new_node_index 的第 0 维度上增加一个维度
        # tensor：(1,80)
        sub_index = torch.randint(self.num_nodes, (1, sub)).to(device)  # 随机产生sub个索引 ,形状为 [1, sub] 的张量,还要放到device上
        new_node_index = torch.squeeze(torch.cat((new_node_index, sub_index), 1), 0)
        # 在第 1 维度上拼接，然后移除第 0 维度  tensor:(100,)
        return new_node_index

    def forward(self, inputs, node_feas, labels=None, batches_seen=None, batch_idx=None):
        """
        :param inputs: shape (seq_len, batch_size, num_sensor * input_dim)
        :param labels: shape (horizon, batch_size, num_sensor * output)
        :param batches_seen: batches seen till now
        :return: output: (self.horizon, batch_size, self.num_nodes * self.output_dim)
        """
        # print(node_feas.shape)
        x = node_feas.view(self.num_nodes, -1)
        if self.emb_dim == 200:
            x = self.fc3(x)
            x = F.relu(x)
            x = x.view(self.num_nodes, -1)
        else:  # initial embedding dimension 2000, if change , need modify here
            x = self.fc3(x)
            x = F.relu(x)
            x = self.fc4(x)
            x = F.relu(x)
            x = self.fc5(x)
            x = F.relu(x)

        x = self.bn3(x)  # node embedding: (N, d)

        # filtering function applied here
        if self.num_nodes < 1600:
            # no need filtering for graph less than 1600 nodes as GPU should be able to handle this,
            # also can DIY upon your device
            # 不需要过滤少于 1600 个节点的图形，因为 GPU 应该能够处理这个问题，也可以在你的设备上 DIY
            receivers = torch.repeat_interleave(x, x.shape[0], axis=0)
            senders = torch.tile(x, (x.shape[0], 1))
        else:
            if batch_idx < 100 and batches_seen < 50:  # 原本batches_seen是50，我觉得是有问题的
                # self._logger.info("Current num_batches:{}".format(batch_idx))
                self.node_index = self.filter_neigb(x, self.node_index, self.sub)
            else:
                self.node_index = self.node_index[0, :]
            senders = []
            # start_time = time.time()
            for t in range(x.size(0)):
                senders.append(x[self.node_index, :])
            senders = torch.stack(senders)
            # end_time1 = time.time()
            # print('Time to build sender is: ', end_time1 - start_time )
            senders = torch.reshape(senders, (self.num_nodes * self.neigb, -1))
            receivers = torch.repeat_interleave(x, self.neigb, axis=0)

        x = torch.cat([senders, receivers], dim=1)
        # print('X shape is: ', x.shape)
        adj_list = []
        if self.num_heads == 1:
            x = torch.relu(self.fc_out(x))
            x = self.fc_cat(x)
            adj = entmax_adj(x)
            adj = adj[:, 0].clone().reshape(self.num_nodes, -1)
            adj_save = adj.clone().detach()
        else:
            for i, attention in enumerate(self.att_block):
                adj = attention(x)
                adj_list.append(adj)
                # print('adj shape is: ', adj.shape)
            adj = torch.stack(adj_list, dim=1)
            adj = torch.squeeze(adj, dim=2)
            # print('adj shape after stack and squeeze is: ', adj.shape)
            adj = self.att_fc(adj)
            adj_save = adj.clone().detach()
            # adj = unity(adj)
            adj = adj.clone().reshape(self.num_nodes, -1)
            adj = entmax_bisect(adj, torch.tensor(1.3).to(device), dim=1) # 这最后一步是多加的


        # DCGRU部分
        if self.num_nodes < 1600:
            mask = torch.eye(self.num_nodes, self.num_nodes).bool().to(device)
            adj.masked_fill_(mask, 0)
        # print(inputs.shape)
        # print('start encoding')
        encoder_hidden_state = self.encoder(inputs, adj, self.node_index)
        self._logger.debug("Encoder complete, starting decoder")
        # print('start decoding')
        outputs_1 = self.decoder(encoder_hidden_state, adj, self.node_index, labels, batches_seen=batches_seen)

        # 将node_index 还原成（1918，100）   如果小于1600，这两行要注释掉
        self.node_index = torch.unsqueeze(self.node_index, 0)
        self.node_index = torch.repeat_interleave(self.node_index, self.num_nodes, 0)

        if self.kan_mode != 'parallel':
            if batches_seen == 0:
                self._logger.info(
                    "Total trainable parameters {}".format(count_parameters(self))
                )
            return outputs_1, x.softmax(-1)[:, 0].clone().reshape(self.num_nodes, -1), adj_save

        # KAN网络
        batch_size = inputs.size(1)
        kan_inputs = inputs.view(self.seq_len, batch_size, self.num_nodes, self.input_dim)
        # (seq_len, batch_size, num_sensor, input_dim)
        kan_inputs = kan_inputs.permute(1, 2, 0, 3)  # (batch_size, num_sensor, seq_len, input_dim)
        kan_inputs = kan_inputs.reshape(batch_size, self.num_nodes, -1)
        # (batch_size, num_sensor, seq_len * input_dim)

        outputs_2 = self.kan_model(kan_inputs)  # (batch_size, num_sensor, horizon * output_dim)
        outputs_2 = outputs_2.reshape(batch_size, self.num_nodes, self.horizon, self.output_dim)
        outputs_2 = outputs_2.permute(2, 0, 1, 3)  # (horizon, batch_size, num_sensor, output_dim)
        outputs_2 = outputs_2.reshape(self.horizon, batch_size, -1)
        # (horizon, batch_size, num_sensor * output_dim)

        # self._logger.debug("Decoder complete")
        if batches_seen == 0:
            self._logger.info(
                "Total trainable parameters {}".format(count_parameters(self))
            )
        # outputs = outputs_1 * 0.5 + outputs_2 * 0.5
        # outputs = outputs_1

        # 设定 warm-up 的 batch 数
        # warm_up_batches = 12000
        # if batches_seen < warm_up_batches:
        #     # 强制 w 为 0.5，且由于此路径不经过 self.fusion_weight，
        #     # 此时 fusion_weight 不会接收到梯度更新
        #     w = torch.tensor(0.2, device=device)
        # else:
        #     # 正常开启 sigmoid 激活和梯度回传
        #     # 计算自适应权重 (保证在 0 到 1 之间)
        #     w = torch.sigmoid(self.fusion_weight)
        # w = torch.sigmoid(self.fusion_weight)

        # 计算权重向量并映射到 0~1 之间
        w = torch.sigmoid(self.fusion_weight)

        # 为了进行广播计算，将 w 的形状调整为 (12, 1, 1),对应(horizon, batch_size, num_sensor * output_dim)
        # 这样它就能自动作用于 (horizon=12, batch_size, nodes*dim) 的每一个元素
        w_reshaped = w.view(self.horizon, 1, 1)

        outputs = outputs_1 * (1 - w_reshaped) + outputs_2 * w_reshaped
        # outputs = outputs_1 * (1 - w) + outputs_2 * w
        # outputs = outputs_1 * 0.8 + outputs_2 * 0.2
        # outputs = outputs_2

        return outputs, x.softmax(-1)[:, 0].clone().reshape(self.num_nodes, -1), adj_save
