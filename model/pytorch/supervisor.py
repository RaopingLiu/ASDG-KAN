import torch
# from torch.utils.tensorboard import SummaryWriter
import numpy as np
from lib import utils
from model.pytorch.model import SAGDFNModel
from model.pytorch.loss import masked_mae_loss, masked_mape_loss, masked_rmse_loss, masked_mse_loss
import pandas as pd
import os
import time
import swanlab

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class SAGDFNSupervisor:
    def __init__(self, save_adj_name, **kwargs):
        self._kwargs = kwargs
        self._data_kwargs = kwargs.get('data')
        self._model_kwargs = kwargs.get('model')
        # 窗口实验只需在 YAML 修改 model.seq_len，数据加载和编码器共用这个长度。
        # 例如双维输入 18 步时，KAN 的 layers_hidden 首项应为 18 × 2 = 36。
        steps = self._model_kwargs['seq_len']
        if self._data_kwargs.get('history_steps', steps) != steps:
            raise ValueError("data.history_steps 与 model.seq_len 不一致，请删除 YAML 中的 history_steps")
        self._data_kwargs['history_steps'] = steps
        self._train_kwargs = kwargs.get('train')
        self.opt = self._train_kwargs.get('optimizer')
        self.max_grad_norm = self._train_kwargs.get('max_grad_norm', 1.)
        self.threshold = self._model_kwargs.get('threshold', 0.5)
        self.emb_dim = self._model_kwargs.get('emb_dim')
        self.save_adj_name = save_adj_name
        self.num_sample = self._train_kwargs.get('num_sample')

        # logging.
        swanlab.init(project="SAGDFN", config=kwargs, **kwargs.get("tracking", {}))
        self._log_dir = self._get_log_dir(kwargs)
        # self._writer = SummaryWriter('runs/' + self._log_dir)  # 这个好像是tensorboard的，不知道可不可以去掉
        log_level = self._kwargs.get('log_level', 'INFO')
        self._logger = utils.get_logger(self._log_dir, __name__, 'info.log', level=log_level)

        #  data set
        self._data = utils.load_dataset(**self._data_kwargs)  # 这里在导入数据
        self.standard_scaler = self._data['scaler']

        # print('Initial, before loading data')
        # Feas
        # df_s.iloc[:, :] 选取所有行和列（相当于直接使用 df）
        # .max() 计算每一列的最大值，返回一个 Series（类似字典的结构，包含列名和对应的最大值）
        # .values 提取这些最大值，转换为 NumPy 数组
        # 最终将最大值数组存储到 self.max_value 中
        if self._data_kwargs['dataset_dir'] == 'data/METR-LA':
            df = pd.read_hdf('./data/metr-la.h5')
        elif self._data_kwargs['dataset_dir'] == 'data/PEMS-BAY':
            df = pd.read_hdf('./data/pems-bay.h5')
        elif self._data_kwargs['dataset_dir'] == 'data/Carpark':
            df = pd.read_hdf('./data/carpark_05_06.h5')
        else:
            df = pd.read_hdf('./data/carpark_05_06.h5')
        max_map = df.max()
        max_value = max_map.values
        self.max_value = max_value

        num_samples = df.shape[1]
        # num_train = round(num_samples * 0.7)
        # df = df[:num_train].values
        # np.random.seed(101)
        df = np.random.rand(num_samples, self.emb_dim)  # ( of nodes, embedding dimensions)

        scaler = utils.StandardScaler(mean=df.mean(), std=df.std())
        train_feas = scaler.transform(df)
        self._train_feas = torch.Tensor(train_feas).to(device)
        print("SAGDFNSupervisor初始化", self._train_feas.shape)

        k = self._train_kwargs.get('knn_k')
        knn_metric = 'cosine'
        from sklearn.neighbors import kneighbors_graph
        g = kneighbors_graph(train_feas.T, k, metric=knn_metric)
        g = np.array(g.todense(), dtype=np.float32)
        self.adj_mx = torch.Tensor(g).to(device)
        self.num_nodes = int(self._model_kwargs.get('num_nodes', 1))
        self.input_dim = int(self._model_kwargs.get('input_dim', 1))
        self.seq_len = int(self._model_kwargs.get('seq_len'))  # for the encoder
        self.output_dim = int(self._model_kwargs.get('output_dim', 1))
        self.use_curriculum_learning = bool(
            self._model_kwargs.get('use_curriculum_learning', False))
        self.horizon = int(self._model_kwargs.get('horizon', 1))  # for the decoder

        # print('Before setup model')
        # setup model
        SAGDFN_model = SAGDFNModel(self._logger, **self._model_kwargs)
        # print('before cuda')
        self.SAGDFN_model = SAGDFN_model.to(device) if torch.cuda.is_available() else SAGDFN_model
        self._logger.info("Model created with threshold: {}".format(self.threshold))

        self._epoch_num = self._train_kwargs.get('epoch', 0)
        if self._epoch_num > 0:
            self.load_model()
        # print(self._epoch_num )
        # print('After setup model')

    @staticmethod
    def _get_log_dir(kwargs):
        log_dir = kwargs['train'].get('log_dir')
        if log_dir is None:
            batch_size = kwargs['data'].get('batch_size')
            learning_rate = kwargs['train'].get('base_lr')
            max_diffusion_step = kwargs['model'].get('max_diffusion_step')
            num_rnn_layers = kwargs['model'].get('num_rnn_layers')
            rnn_units = kwargs['model'].get('rnn_units')
            structure = '-'.join(
                ['%d' % rnn_units for _ in range(num_rnn_layers)])
            horizon = kwargs['model'].get('horizon')
            filter_type = kwargs['model'].get('filter_type')
            filter_type_abbr = 'L'
            if filter_type == 'random_walk':
                filter_type_abbr = 'R'
            elif filter_type == 'dual_random_walk':
                filter_type_abbr = 'DR'
            run_id = 'SAGDFN_%s_%d_h_%d_%s_lr_%g_bs_%d_%s/' % (
                filter_type_abbr, max_diffusion_step, horizon,
                structure, learning_rate, batch_size,
                time.strftime('%m%d%H%M%S'))
            base_dir = kwargs.get('base_dir')
            log_dir = os.path.join(base_dir, run_id)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        return log_dir

    def save_model(self, epoch):
        if not os.path.exists('models/'):
            os.makedirs('models/')

        config = dict(self._kwargs)
        config['model_state_dict'] = self.SAGDFN_model.state_dict()
        config['epoch'] = epoch
        torch.save(config, 'models/epo%d.tar' % epoch)
        self._logger.info("Saved model at {}".format(epoch))
        return 'models/epo%d.tar' % epoch

    def load_model(self):
        self._setup_graph()
        assert os.path.exists('models/epo%d.tar' % self._epoch_num), 'Weights at epoch %d not found' % self._epoch_num
        checkpoint = torch.load('models/epo%d.tar' % self._epoch_num, map_location='cpu')
        self.SAGDFN_model.load_state_dict(checkpoint['model_state_dict'])
        self._logger.info("Loaded model at {}".format(self._epoch_num))

    def _setup_graph(self):
        with torch.no_grad():
            self.SAGDFN_model = self.SAGDFN_model.eval()

            val_iterator = self._data['val_loader'].get_iterator()

            for _, (x, y) in enumerate(val_iterator):
                x, y = self._prepare_data(x, y)
                # print(x.shape, y.shape,self._train_feas.shape)
                output = self.SAGDFN_model(x, self._train_feas)
                print(x.shape, y.shape, self._train_feas.shape)
                break

    def train(self, **kwargs):
        # print('Into the train')
        kwargs.update(self._train_kwargs)
        return self._train(**kwargs)

    def evaluate(self, dataset='val', batches_seen=0, epoch_num=None):
        """
        Computes mean L1Loss
        :return: mean L1Loss
        """
        with torch.no_grad():
            self.SAGDFN_model = self.SAGDFN_model.eval()

            val_iterator = self._data['{}_loader'.format(dataset)].get_iterator()
            losses = []
            mapes = []
            # rmses = []
            mses = []

            l_3 = []
            m_3 = []
            r_3 = []
            l_6 = []
            m_6 = []
            r_6 = []
            l_12 = []
            m_12 = []
            r_12 = []

            for batch_idx, (x, y) in enumerate(val_iterator):
                x, y = self._prepare_data(x, y)

                output, mid_output, adj_save = self.SAGDFN_model(x, self._train_feas, y, 100 * 50,
                                                                 100 * 50)  # 后面两个100*50是啥

                loss = self._compute_loss(y, output, torch.Tensor(self.max_value).to(device))
                y_true = self.standard_scaler.inverse_transform(y) * torch.Tensor(self.max_value).to(y.device)
                y_pred = self.standard_scaler.inverse_transform(output) * torch.Tensor(self.max_value).to(y.device)
                mapes.append(masked_mape_loss(y_pred, y_true).item())  # item()是tensor转化为float
                mses.append(masked_mse_loss(y_pred, y_true).item())
                # rmses.append(masked_rmse_loss(y_pred, y_true).item())
                losses.append(loss.item())

                # Followed the DCRNN TensorFlow Implementation
                l_3.append(masked_mae_loss(y_pred[2:3], y_true[2:3]).item())
                m_3.append(masked_mape_loss(y_pred[2:3], y_true[2:3]).item())
                r_3.append(masked_mse_loss(y_pred[2:3], y_true[2:3]).item())
                l_6.append(masked_mae_loss(y_pred[5:6], y_true[5:6]).item())
                m_6.append(masked_mape_loss(y_pred[5:6], y_true[5:6]).item())
                r_6.append(masked_mse_loss(y_pred[5:6], y_true[5:6]).item())
                l_12.append(masked_mae_loss(y_pred[11:12], y_true[11:12]).item())
                m_12.append(masked_mape_loss(y_pred[11:12], y_true[11:12]).item())
                r_12.append(masked_mse_loss(y_pred[11:12], y_true[11:12]).item())

            mean_loss = np.mean(losses)
            mean_mape = np.mean(mapes)
            mean_rmse = np.sqrt(np.mean(mses))
            # mean_rmse = np.mean(rmses) #another option

            if dataset == 'test':
                # Followed the DCRNN PyTorch Implementation
                message = 'this is evaluate\nTest: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(mean_loss, mean_mape,
                                                                                                   mean_rmse)
                self._logger.info(message)
                # 这里不用swanlab，因为要传出去，外面会log的

                # Followed the DCRNN TensorFlow Implementation
                message = 'Horizon 15mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_3), np.mean(m_3),
                                                                                           np.sqrt(np.mean(r_3)))
                self._logger.info(message)
                swanlab.log({"l_3": np.mean(l_3), "m_3": np.mean(m_3), "r_3": np.sqrt(np.mean(r_3))}, step=epoch_num)

                message = 'Horizon 30mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_6), np.mean(m_6),
                                                                                           np.sqrt(np.mean(r_6)))
                self._logger.info(message)
                swanlab.log({"l_6": np.mean(l_6), "m_6": np.mean(m_6), "r_6": np.sqrt(np.mean(r_6))}, step=epoch_num)

                message = 'Horizon 60mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_12), np.mean(m_12),
                                                                                           np.sqrt(np.mean(r_12)))
                self._logger.info(message)
                swanlab.log({"l_12": np.mean(l_12), "m_12": np.mean(m_12), "r_12": np.sqrt(np.mean(r_12))}, step=epoch_num)

            # self._writer.add_scalar('{} loss'.format(dataset), mean_loss, batches_seen)

            return mean_loss, mean_mape, mean_rmse

    def predict(self, dataset='val', batches_seen=0, epoch_num=None):
        """
        Computes mean L1Loss
        :return: mean L1Loss
        """
        with torch.no_grad():
            self.SAGDFN_model = self.SAGDFN_model.eval()

            val_iterator = self._data['{}_loader'.format(dataset)].get_iterator()
            losses = []
            mapes = []
            # rmses = []
            mses = []

            l_3 = []
            m_3 = []
            r_3 = []
            l_6 = []
            m_6 = []
            r_6 = []
            l_12 = []
            m_12 = []
            r_12 = []

            y_truths = []
            y_preds = []
            # start_time = time.time()
            for batch_idx, (x, y) in enumerate(val_iterator):
                x, y = self._prepare_data(x, y)

                output, mid_output, adj_save = self.SAGDFN_model(x, self._train_feas, y, 100 * 50, 100 * 50)

                loss = self._compute_loss(y, output, torch.Tensor(self.max_value).to(device))
                y_true = self.standard_scaler.inverse_transform(y) * torch.Tensor(self.max_value).to(y.device)
                y_pred = self.standard_scaler.inverse_transform(output) * torch.Tensor(self.max_value).to(y.device)
                mapes.append(masked_mape_loss(y_pred, y_true).item())
                mses.append(masked_mse_loss(y_pred, y_true).item())
                # rmses.append(masked_rmse_loss(y_pred, y_true).item())
                losses.append(loss.item())

                y_truths.append(y_true.cpu())
                y_preds.append(y_pred.cpu())

                # Followed the DCRNN TensorFlow Implementation
                l_3.append(masked_mae_loss(y_pred[2:3], y_true[2:3]).item())
                m_3.append(masked_mape_loss(y_pred[2:3], y_true[2:3]).item())
                r_3.append(masked_mse_loss(y_pred[2:3], y_true[2:3]).item())
                l_6.append(masked_mae_loss(y_pred[5:6], y_true[5:6]).item())
                m_6.append(masked_mape_loss(y_pred[5:6], y_true[5:6]).item())
                r_6.append(masked_mse_loss(y_pred[5:6], y_true[5:6]).item())
                l_12.append(masked_mae_loss(y_pred[11:12], y_true[11:12]).item())
                m_12.append(masked_mape_loss(y_pred[11:12], y_true[11:12]).item())
                r_12.append(masked_mse_loss(y_pred[11:12], y_true[11:12]).item())

            # end_time = time.time()
            # message = 'Test consuming time: {:.1f}s'.format(end_time - start_time)
            # self._logger.info(message)
            mean_loss = np.mean(losses)
            mean_mape = np.mean(mapes)
            mean_rmse = np.sqrt(np.mean(mses))
            # mean_rmse = np.mean(rmses) #another option

            y_preds = np.concatenate(y_preds, axis=1)
            y_truths = np.concatenate(y_truths, axis=1)

            if dataset in ['test', 'test1', 'test2', 'test3', 'test4']:

                # ### Change the Y_hat and Y dir
                if 'Carpark' in self._data_kwargs['dataset_dir']:
                    np.savez_compressed(os.path.join(self._log_dir, 'y_preds_carpark.npz'), y_preds)
                    np.savez_compressed(os.path.join(self._log_dir, 'y_truths_carpark.npz'), y_truths)
                    self._logger.info('Saved test predictions and ground truths to %s', self._log_dir)
                    # # np.savez_compressed('./data/adj_save.npz', adj_save.cpu())
                    error = y_preds - y_truths

                    # message = 'Test dateset is {}, shape is {}'.format(dataset, y_preds.shape)
                    # self._logger.info(message)

                    error_tensor = torch.from_numpy(error)
                    error_ratio = torch.mean(abs(error_tensor), [1]).cpu().numpy()

                    # df_s = pd.read_hdf('/home_nfs/jiangyue/github/SAGDFN_test/data/carpark_full.h5')
                    # # df_s = pd.read_hdf('/home/user1/data/carpark/DCRNN/carpark_full_DCRNN_type.h5')
                    # max_map = df_s.iloc[:,:].max()
                    # max_value = max_map.values
                    error_scaled = error_ratio  # * self.max_value   # 上面乘了下面这里就先注释掉
                    a = np.mean(error_scaled, axis=1)
                    message = 'this is predict\nTest MAE for 15 mins 30 mins 60mins prediction: {:.4f}, {:.4f}, {:.4f}'.format(
                        a[2],
                        a[5],
                        a[11])
                    self._logger.info(message)
                if self._data_kwargs['dataset_dir'] == 'data/METR-LA':
                    # Change the Y_hat and Y dir
                    np.savez_compressed(os.path.join(self._log_dir, 'y_preds_METR.npz'), y_preds)
                    np.savez_compressed(os.path.join(self._log_dir, 'y_truths_METR.npz'), y_truths)
                count = 0
                adj_map = adj_save.cpu()
                # if adj_map.shape[0] == adj_map.shape[1]:
                for t in range(adj_map.shape[0]):
                    for k in range(adj_map.shape[1]):
                        if adj_map[t][k] > self.threshold:
                            count += 1
                # else:
                #     for t in range(adj_map.shape[0]):
                #         if adj_map[t][0]>self.threshold:
                #                 count+=1 
                # message = 'Total edges in the final adj matrix: {}'.format(count)
                # self._logger.info(message)

                # Followed the DCRNN PyTorch Implementation
                message = 'this is predict\nTest: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(mean_loss, mean_mape,
                                                                                                  mean_rmse)
                self._logger.info(message)

                # Followed the DCRNN TensorFlow Implementation
                message = 'Horizon 15mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_3), np.mean(m_3),
                                                                                           np.sqrt(np.mean(r_3)))
                self._logger.info(message)
                swanlab.log({"l_3": np.mean(l_3), "m_3": np.mean(m_3), "r_3": np.sqrt(np.mean(r_3))}, step=epoch_num)

                message = 'Horizon 30mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_6), np.mean(m_6),
                                                                                           np.sqrt(np.mean(r_6)))
                self._logger.info(message)
                swanlab.log({"l_6": np.mean(l_6), "m_6": np.mean(m_6), "r_6": np.sqrt(np.mean(r_6))}, step=epoch_num)

                message = 'Horizon 60mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(np.mean(l_12), np.mean(m_12),
                                                                                           np.sqrt(np.mean(r_12)))
                self._logger.info(message)
                swanlab.log({"l_12": np.mean(l_12), "m_12": np.mean(m_12), "r_12": np.sqrt(np.mean(r_12))}, step=epoch_num)

            # self._writer.add_scalar('{} loss'.format(dataset), mean_loss, batches_seen)

            return mean_loss, mean_mape, mean_rmse

    def _train(self, base_lr,
               steps, patience=200, epochs=100, lr_decay_ratio=0.1, log_every=1, save_model=0,
               test_every_n_epochs=10, epsilon=1e-8, **kwargs):
        # steps is used in learning rate - will see if you need to use it?
        min_val_loss = float('inf')
        # 单独记录最佳权重的验证误差，避免影响原有早停判断。
        best_checkpoint_loss = float('inf')
        wait = 0
        if self.opt == 'adam':
            optimizer = torch.optim.Adam(self.SAGDFN_model.parameters(), lr=base_lr, eps=epsilon)
        elif self.opt == 'sgd':
            optimizer = torch.optim.SGD(self.SAGDFN_model.parameters(), lr=base_lr)
        else:
            optimizer = torch.optim.Adam(self.SAGDFN_model.parameters(), lr=base_lr, eps=epsilon)

        # # === 修改开始: 为 fusion_weight 设置独立学习率 ===
        # # 1. 找到 fusion_weight 参数对象
        # fusion_param = self.SAGDFN_model.fusion_weight
        # fusion_param_id = id(fusion_param)
        #
        # # 2. 过滤出其他所有参数 (使用 id 防止重复或遗漏)
        # base_params = filter(lambda p: id(p) != fusion_param_id, self.SAGDFN_model.parameters())
        #
        # # 3. 定义参数组列表x
        # # 注意：这里我们给 fusion_weight 乘以 10 倍的学习率
        # param_groups = [
        #     {'params': base_params, 'lr': base_lr},
        #     {'params': [fusion_param], 'lr': base_lr * 10}
        # ]
        #
        # # 4. 初始化优化器
        # if self.opt == 'adam':
        #     optimizer = torch.optim.Adam(param_groups, lr=base_lr, eps=epsilon)
        # elif self.opt == 'sgd':
        #     optimizer = torch.optim.SGD(param_groups, lr=base_lr)
        # else:
        #     optimizer = torch.optim.Adam(param_groups, lr=base_lr, eps=epsilon)
        # # === 修改结束 ===

        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=steps, gamma=float(lr_decay_ratio))
        # 这里学习率衰减

        self._logger.info('Start training ...')

        # this will fail if model is loaded with a changed batch_size
        num_batches = self._data['train_loader'].num_batch  # num_batch:192
        self._logger.info("num_batches:{}".format(num_batches))

        batches_seen = num_batches * self._epoch_num

        loss_hist = []

        for epoch_num in range(self._epoch_num, epochs):
            print("Num of epoch:", epoch_num)
            # 获取当前设备上预留的显存
            reserved_memory = torch.cuda.memory_reserved()
            print(f"Reserved_memory:{reserved_memory / (1024 ** 3):.2f} GB")
            self.SAGDFN_model = self.SAGDFN_model.train()
            train_iterator = self._data['train_loader'].get_iterator()
            # 这段代码定义了一个 批次数据迭代器（batch iterator），用于按批次（batch）生成训练数据 (x_i, y_i)
            losses = []
            start_time = time.time()

            for batch_idx, (x, y) in enumerate(train_iterator):
                # print(batch_idx)
                optimizer.zero_grad()
                x, y = self._prepare_data(x, y)
                output, mid_output, adj_save = self.SAGDFN_model(x, self._train_feas, y, batches_seen, batch_idx)
                # if (epoch_num % epochs) == epochs - 1:
                #     output, mid_output, adj_save = self.SAGDFN_model(x, self._train_feas, y, batches_seen, batch_idx)
                #     # 这里不应该是和上面一样的，应该是做了什么但是没有想到，也许是没保存？总之多了这一步会消耗很多现存，额外消耗的

                # 注意：部分 GRU 参数由 LayerParams 在首次前向时才创建并注册。
                # 初始优化器可能尚未包含这些参数，此处重建以确保它们能被更新。
                # 不要直接删除：否则参数即使有梯度，optimizer.step() 也可能不会更新它们。
                # 若以后提前初始化全部参数，应先确认优化器已包含它们，再考虑移除此重建。
                if batches_seen == 0:
                    if self.opt == 'adam':
                        optimizer = torch.optim.Adam(self.SAGDFN_model.parameters(), lr=base_lr, eps=epsilon)
                    elif self.opt == 'sgd':
                        optimizer = torch.optim.SGD(self.SAGDFN_model.parameters(), lr=base_lr)
                    else:
                        optimizer = torch.optim.Adam(self.SAGDFN_model.parameters(), lr=base_lr, eps=epsilon)
                    # 调度器必须绑定重新创建的优化器。
                    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                        optimizer, milestones=steps, gamma=float(lr_decay_ratio))

                self.SAGDFN_model.to(device)

                loss = self._compute_loss(y, output, torch.Tensor(self.max_value).to(device))  # 这个是用来返回损失梯度运算的
                losses.append(loss.item())
                # print('loss shape is: ', loss)

                self._logger.debug(loss.item())
                swanlab.log({"loss": loss.item()}, step=batches_seen)
                batches_seen += 1
                loss.backward()

                # gradient clipping - this does it in place
                torch.nn.utils.clip_grad_norm_(self.SAGDFN_model.parameters(), self.max_grad_norm)

                optimizer.step()
            self._logger.info("epoch complete")
            lr_scheduler.step()
            self._logger.info("evaluating now!")
            end_time = time.time()

            val_loss, val_mape, val_rmse = self.evaluate(dataset='val', batches_seen=batches_seen)  # 先进行val集
            end_time2 = time.time()
            # self._writer.add_scalar('training loss',
            #                         np.mean(losses),
            #                         batches_seen)


            # w = torch.sigmoid(self.SAGDFN_model.fusion_weight).item()
            # self._logger.info('w : %f', w)
            # swanlab.log({"w": w})

            w_list = torch.sigmoid(self.SAGDFN_model.fusion_weight).detach().cpu().numpy().tolist()
            self._logger.info('w : [%s]', w_list)
            # 融合权重按 Epoch 记录，避免批次日志影响横坐标。
            w_log_dict = {}
            # 第二步：使用 for 循环，一个一个提取并记录
            for i, w_val in enumerate(w_list):
                step_idx = i + 1  # 让索引从 1 开始，代表第 1 步到第 12 步
                # 逐个装入 SwanLab 字典
                w_log_dict[f"w_{step_idx}"] = w_val
            # 将循环收集到的 12 个权重，一次性打点记录到 SwanLab
            swanlab.log(w_log_dict, step=epoch_num)

            if (epoch_num % log_every) == log_every - 1:
                message = 'Epoch [{}/{}] ({}) train_mae: {:.4f}, val_mae: {:.4f}, val_mape: {:.4f}, val_rmse: {:.4f}, lr: {:.6f}, ' \
                          '{:.1f}s, {:.1f}s'.format(epoch_num, epochs, batches_seen,
                                                    np.mean(losses), val_loss, val_mape, val_rmse,
                                                    optimizer.param_groups[0]['lr'],
                                                    (end_time - start_time), (end_time2 - start_time))
                self._logger.info(message)
                swanlab.log({"train_mae": np.mean(losses), "val_loss": val_loss, "val_mape": val_mape, "val_rmse": val_rmse}, step=epoch_num)

            # YAML 顶层设置 keep_best: true 时，按验证集 MAE 保存本次运行的最佳权重。
            if self._kwargs.get('keep_best') and val_loss < best_checkpoint_loss:
                path = os.path.join(self._log_dir, 'best_val.pt')
                torch.save(dict(epoch=epoch_num, val_mae=float(val_loss),
                                model=self.SAGDFN_model.state_dict(), config=self._kwargs), path + '.tmp')
                os.replace(path + '.tmp', path)
                best_checkpoint_loss = val_loss
            if (epoch_num % test_every_n_epochs) == test_every_n_epochs - 1:
                test_loss, test_mape, test_rmse = self.evaluate(dataset='test', batches_seen=batches_seen, epoch_num=epoch_num)
                message = 'Epoch [{}/{}] ({}) train_mae: {:.4f}, test_mae: {:.4f}, test_mape: {:.4f}, test_rmse: {:.4f}, lr: {:.6f}, ' \
                          '{:.1f}s, {:.1f}s'.format(epoch_num, epochs, batches_seen,
                                                    np.mean(losses), test_loss, test_mape, test_rmse,
                                                    optimizer.param_groups[0]['lr'],
                                                    (end_time - start_time), (end_time2 - start_time))
                self._logger.info(message)
                swanlab.log({"test_loss": test_loss, "test_mape": test_mape, "test_rmse": test_rmse}, step=epoch_num)

            # if val_loss < min_val_loss:  # 小了再做test集
            #     wait = 0
            #     if save_model:
            #         model_file_name = self.save_model(epoch_num)
            #         self._logger.info(
            #             'Val loss decrease from {:.4f} to {:.4f}, '
            #             'saving to {}'.format(min_val_loss, val_loss, model_file_name))
            #     min_val_loss = val_loss
            #
            #     test_loss, test_mape, test_rmse = self.predict(dataset='test', batches_seen=batches_seen)  # 预测并测出损失
            #     end_time3 = time.time()
            #     message = 'Epoch [{}/{}] ({}) train_mae: {:.4f}, test_mae: {:.4f}, test_mape: {:.4f}, test_rmse: {:.4f}, lr: {:.6f}, ' \
            #               'validation time{:.1f}s, testing time{:.1f}s'.format(epoch_num, epochs, batches_seen,
            #                                                                    np.mean(losses), test_loss, test_mape,
            #                                                                    test_rmse,
            #                                                                    lr_scheduler.get_lr()[0],
            #                                                                    (end_time2 - end_time),
            #                                                                    (end_time3 - end_time2))
            #     self._logger.info(message)
            #     swanlab.log({"test_loss": test_loss, "test_mape": test_mape, "test_rmse": test_rmse})

            elif val_loss >= min_val_loss:
                wait += 1
                if wait == patience:
                    self._logger.warning('Early stopping at epoch: %d' % epoch_num)
                    break
            loss_hist.append(val_loss)
            folder = self._log_dir if self._kwargs.get('keep_best') else './data'
            np.savez_compressed(os.path.join(folder, 'loss_hist_full.npz'), loss_hist=loss_hist)

        # 训练结束后用验证集 MAE 最低的模型导出测试集预测结果。
        if self._kwargs.get('keep_best') and best_checkpoint_loss < float('inf'):
            path = os.path.join(self._log_dir, 'best_val.pt')
            checkpoint = torch.load(path, map_location='cpu')
            self.SAGDFN_model.load_state_dict(checkpoint['model'])
            self._logger.info('Exporting test predictions from best validation epoch %d (val_mae: %.4f)',
                              checkpoint['epoch'], checkpoint['val_mae'])
            self.predict(dataset='test', epoch_num=checkpoint['epoch'])

    def _prepare_data(self, x, y):
        x, y = self._get_x_y(x, y)
        x, y = self._get_x_y_in_correct_dims(x, y)
        return x.to(device), y.to(device)

    def _get_x_y(self, x, y):
        """
        :param x: shape (batch_size, seq_len, num_sensor, input_dim)
        :param y: shape (batch_size, horizon, num_sensor, input_dim)
        :returns x shape (seq_len, batch_size, num_sensor, input_dim)
                 y shape (horizon, batch_size, num_sensor, input_dim)
        """
        x = torch.from_numpy(x).float()  # NumPy数组转PyTorch张量
        y = torch.from_numpy(y).float()
        self._logger.debug("X: {}".format(x.size()))
        self._logger.debug("y: {}".format(y.size()))
        x = x.permute(1, 0, 2, 3)  # 调整维度顺序
        y = y.permute(1, 0, 2, 3)
        return x, y

    def _get_x_y_in_correct_dims(self, x, y):
        """
        :param x: shape (seq_len, batch_size, num_sensor, input_dim)
        :param y: shape (horizon, batch_size, num_sensor, input_dim)
        :return: x: shape (seq_len, batch_size, num_sensor * input_dim)
                 y: shape (horizon, batch_size, num_sensor * output_dim)
        """
        batch_size = x.size(1)
        x = x.view(self.seq_len, batch_size, self.num_nodes * self.input_dim)
        y = y[..., :self.output_dim].view(self.horizon, batch_size,
                                          self.num_nodes * self.output_dim)
        return x, y

    def _compute_loss(self, y_true, y_predicted, max_value):
        if max_value.shape[0] == 1918:
            y_true = self.standard_scaler.inverse_transform(y_true)
            y_true = y_true * max_value
            # print('y_true shape is: ', y_true.shape)
            y_predicted = self.standard_scaler.inverse_transform(y_predicted)
            y_predicted = y_predicted * max_value
            # print('y_predicted shape is: ', y_predicted.shape)
            return masked_mae_loss(y_predicted, y_true)  # / 182  后面这个先去掉看看
        else:
            y_true = self.standard_scaler.inverse_transform(y_true)
            y_predicted = self.standard_scaler.inverse_transform(y_predicted)
            return masked_mae_loss(y_predicted, y_true)
