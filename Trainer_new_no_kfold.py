import os
import random
import sys
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, SequentialSampler, RandomSampler
from torchvision import transforms
from tqdm import tqdm

data_dir = '../input/data'
features_dir = '../input/pbv'
image_dir = '../input/images'

"""
Read in the dataset of targets.
conduct train-test split . 
"""


def read_train_test(list_of_date):
    train_df = pd.DataFrame(columns=["backet_id", "target", "date"])
    test_df = pd.DataFrame(columns=["backet_id", "target", "date"])
    for dt in list_of_date:
        targets = pd.read_csv(f"../input/targets/vol_tradebook-{dt}.csv", usecols=["backet_id", "log_return"])
        targets.columns = ["backet_id", "target"]
        targets["date"] = dt
        train_raw, test_raw = train_test_split(targets, test_size=0.2, shuffle=False)
        train_df = train_df.append(train_raw)
        test_df = test_df.append(test_raw)

    print(f'Our training set has {train_df.shape[0]} rows')
    print(f'Our testing set has {test_df.shape[0]} rows')
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# read files by the backet ID
def read_image_by_id(backet_id, dt):
    try:
        in_dir = f"{data_dir}/{dt}/{backet_id * 300}~{backet_id * 300 + 240}.npy"
        img = np.load(in_dir)
        return img
    except FileNotFoundError:
        print("image not found, invalid id")


# read files by the backet ID
def read_features_by_id(backet_id, dt):
    try:
        in_dir = f"{features_dir}/agg_features_{dt}.csv"
        all_features = pd.read_csv(in_dir)
        feature = all_features[all_features["time"] == backet_id * 300]
        feature = feature.loc[:, feature.columns != 'time']
        return feature.to_numpy()
    except FileNotFoundError:
        print("features not found, invalid id")


class PreprocessingPipeline:

    def __init__(self, df_train, df_test, n_splits, shuffle, random_state):
        self.df_train = df_train.copy(deep=True)
        self.df_test = df_test.copy(deep=True)
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _get_folds(self):
        skf = KFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
        for fold, (_, val_idx) in enumerate(skf.split(X=self.df_train), 1):
            self.df_train.loc[val_idx, 'fold'] = fold
        self.df_train['fold'] = self.df_train['fold'].astype(np.uint8)

    def _get_kmeans(self):
        train_p = self.df_train.pivot(index='time_id', columns='stock_id', values='target')
        corr = train_p.corr()
        ids = corr.index
        kmeans = KMeans(n_clusters=self.n_splits, random_state=0).fit(corr.values)

        l = []
        for n in range(self.n_splits):
            l.append([(x - 1) for x in ((ids + 1) * (kmeans.labels_ == n)) if x > 0])

        n = 0
        for i, ind in enumerate(l):
            self.df_train.loc[self.df_train['stock_id'].isin(ind), 'fold'] = int(i)
            self.df_test.loc[self.df_test['stock_id'].isin(ind), 'fold'] = int(i)
            n += 1

        print(f"clustering result: {l}")

    def transform(self):
        # self._label_encode()
        self._get_folds()
        # self._get_kmeans()
        return self.df_train, self.df_test


def draw_learning_curve(training_losses, validation_losses, title, path=None):
    """
    Visualize learning curves of the models

    Parameters
    ----------
    training_losses [array-like of shape (n_epochs)]: Array of training losses computed after every epoch
    validation_losses [array-like of shape (n_epochs)]: Array of validation losses computed after every epoch
    title (str): Title of the plot
    path (str or None): Path of the output file (if path is None, plot is displayed with selected backend)
    """

    fig, ax = plt.subplots(figsize=(32, 8), dpi=100)

    sns.lineplot(
        x=np.arange(1, len(training_losses) + 1),
        y=training_losses,
        ax=ax,
        label='train_loss'
    )
    sns.lineplot(
        x=np.arange(1, len(validation_losses) + 1),
        y=validation_losses,
        ax=ax,
        label='val_loss'
    )

    ax.set_xlabel('Epochs/Steps', size=15, labelpad=12.5)
    ax.set_ylabel('Loss', size=15, labelpad=12.5)
    ax.tick_params(axis='x', labelsize=12.5, pad=10)
    ax.tick_params(axis='y', labelsize=12.5, pad=10)
    ax.legend(prop={'size': 18})
    ax.set_title(title, size=20, pad=15)

    if path is None:
        plt.show()
    else:
        plt.savefig(path)


def set_seed(seed, deterministic_cudnn=False):
    """
    Set random seed for reproducible results

    Parameters
    ----------
    seed (int): Random seed
    deterministic_cudnn (bool): Whether to set deterministic cuDNN or not
    """

    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmspe_metric(y_true, y_pred):
    """
    Calculate root mean squared percentage error between ground-truth and predictions

    Parameters
    ----------
    y_true [array-like of shape (n_samples)]: Ground-truth
    y_pred [array-like of shape (n_samples)]: Predictions

    Returns
    -------
    rmspe (float): Root mean squared percentage error
    """

    rmspe = np.sqrt(np.mean(np.square((y_true - y_pred) / y_true)))
    return rmspe


def rmspe_loss(y_true, y_pred):
    """
    Calculate root mean squared percentage error between ground-truth and predictions

    Parameters
    ----------
    y_true [torch.tensor of shape (n_samples)]: Ground-truth
    y_pred [torch.tensor of shape (n_samples)]: Predictions

    Returns
    -------
    rmspe (torch.FloatTensor): Root mean squared percentage error
    """

    rmspe = torch.sqrt(torch.mean(torch.square((y_true - y_pred) / y_true)))
    return rmspe


def rmse_loss(y_true, y_pred):
    """
    Calculate root mean squared percentage error between ground-truth and predictions

    Parameters
    ----------
    y_true [torch.tensor of shape (n_samples)]: Ground-truth
    y_pred [torch.tensor of shape (n_samples)]: Predictions

    Returns
    -------
    rmspe (torch.FloatTensor): Root mean squared percentage error
    """

    rmse = torch.sqrt(torch.mean(torch.square((y_true - y_pred))))
    return rmse


class FuturesDataset(Dataset):

    def __init__(self, df, is_train=True, flip_probability=0., model_name="resnet"):
        self.df = df
        self.cur_index = 0
        self.flip_prob = flip_probability
        self.is_train = is_train
        self.model_name = model_name

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get the idxth element in the dataset

        Parameters
        ----------
        idx (int): Index of the sample (0 <= idx < len(self.df))

        Returns
        -------
        stock_id_encoded [torch.LongTensor of shape (1)]: Encoded stock_id for stock embeddings
        sequences [torch.FloatTensor of shape (600, 16)]: Concatenated sequences from book and trade data
        target [torch.Tensor of shape (1)]: Target
        """
        #         print(idx)
        sample = self.df.iloc[idx]
        backet_id = int(sample['backet_id'])
        #         images = np.load(f'../input/results/image-{stock_id}.npy', mmap_mode='r')
        #         image = images[time_id_order, :, :, :].reshape((224, 224, 3))
        #         print(image.shape)
        #         image = Image.fromarray(image)
        image = Image.fromarray(read_image_by_id(backet_id, sample["date"]))

        if self.model_name == "resnet":
            preprocess = transforms.Compose([
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.0048207, 0.00484838, 0.00234422], std=[0.11852977, 0.1181781, 0.0595589]),
            ])
        else:
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.0048207, 0.00484838, 0.00234422], std=[0.11852977, 0.1181781, 0.0595589]),
            ])
        sequence = preprocess(image)

        if self.is_train:
            target = sample['target']
            target = torch.as_tensor(target).reshape((-1))
        else:
            target = torch.as_tensor(0.0)

        feature_vector = torch.reshape(torch.as_tensor(read_features_by_id(backet_id, sample["date"])).float(), (-1, ))

        if self.model_name == "custom_affine":
            return feature_vector, target.float(), idx

        if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
            return (sequence, feature_vector), target.float(), idx

        return sequence, target.float(), idx


class Flatten(nn.Module):
    def forward(self, x):
        # print(x.shape)
        return self.flatten(x)

    def flatten(self, x):
        N = x.shape[0]  # read in N, C, H, W
        return x.view(N, -1)  # "flatten" the C * H * W values into a single vector per image

def conv_output_shape(h_w, kernel_size=1, stride=1, pad=0, dilation=1):
    """
    https://discuss.pytorch.org/t/utility-function-for-calculating-the-shape-of-a-conv-output/11173/6
    Utility function for computing output of convolutions
    takes a tuple of (h,w) and returns a tuple of (h,w)
    """

    if type(h_w) is not tuple:
        h_w = (h_w, h_w)

    if type(kernel_size) is not tuple:
        kernel_size = (kernel_size, kernel_size)

    if type(stride) is not tuple:
        stride = (stride, stride)

    if type(pad) is not tuple:
        pad = (pad, pad)

    h = (h_w[0] + (2 * pad[0]) - (dilation * (kernel_size[0] - 1)) - 1) // stride[0] + 1
    w = (h_w[1] + (2 * pad[1]) - (dilation * (kernel_size[1] - 1)) - 1) // stride[1] + 1

    return h, w

class AggreModelType1(nn.Module):
    def __init__(self, model_param):
        super().__init__()
        self.model_parameters = model_param
        h, _ = conv_output_shape(self.model_parameters["img_shape"],
                                      kernel_size=5, pad=2)
        h, _ = conv_output_shape(h, kernel_size=4, stride=4, pad=1)
        h, _ = conv_output_shape(h, kernel_size=3, pad=1)
        h, _ = conv_output_shape(h, kernel_size=4, stride=4, pad=1)
        h, _ = conv_output_shape(h, kernel_size=3, pad=1)
        h, _ = conv_output_shape(h, kernel_size=4, stride=4, pad=0)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, (5, 5), padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((4, 4), padding=1),

            nn.Conv2d(32, 64, (3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((4, 4), padding=1),

            nn.Conv2d(64, 128, (3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AvgPool2d((4, 4)),
            Flatten(),
        )
        self.affine = nn.Sequential(
            nn.Linear(self.model_parameters["n_features"]+h*h*128, 128),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x, y):
        scores = self.conv(x)
        new_x = torch.cat((scores, y), 1)
        scores = self.affine(new_x)
        return scores

class AggreModelType2(nn.Module):
    def __init__(self, model_param, fc_hidden1=512, fc_hidden2=512, drop_p=0.3):
        super(AggreModelType2, self).__init__()
        self.model_parameters = model_param
        self.img_x = model_param["img_shape"]
        self.img_y = self.img_x

        # CNN architechtures
        self.ch1, self.ch2, self.ch3, self.ch4 = 32, 64, 128, 256
        self.k1, self.k2, self.k3, self.k4 = (5, 5), (3, 3), (3, 3), (3, 3)  # 2d kernal size
        self.s1, self.s2, self.s3, self.s4 = (2, 2), (2, 2), (2, 2), (2, 2)  # 2d strides
        self.pd1, self.pd2, self.pd3, self.pd4 = (0, 0), (0, 0), (0, 0), (0, 0)  # 2d padding

        # conv2D output shapes
        self.conv1_outshape = self.conv2D_output_size((self.img_x, self.img_y), self.pd1, self.k1,
                                                 self.s1)  # Conv1 output shape
        self.conv2_outshape = self.conv2D_output_size(self.conv1_outshape, self.pd2, self.k2, self.s2)
        self.conv3_outshape = self.conv2D_output_size(self.conv2_outshape, self.pd3, self.k3, self.s3)
        self.conv4_outshape = self.conv2D_output_size(self.conv3_outshape, self.pd4, self.k4, self.s4)

        # fully connected layer hidden nodes
        self.fc_hidden1, self.fc_hidden2 = fc_hidden1, fc_hidden2
        self.drop_p = drop_p

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=self.ch1, kernel_size=self.k1, stride=self.s1, padding=self.pd1),
            nn.BatchNorm2d(self.ch1, momentum=0.01),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=self.ch1, out_channels=self.ch2, kernel_size=self.k2, stride=self.s2,
                      padding=self.pd2),
            nn.BatchNorm2d(self.ch2, momentum=0.01),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=2),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=self.ch2, out_channels=self.ch3, kernel_size=self.k3, stride=self.s3,
                      padding=self.pd3),
            nn.BatchNorm2d(self.ch3, momentum=0.01),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=2),
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels=self.ch3, out_channels=self.ch4, kernel_size=self.k4, stride=self.s4,
                      padding=self.pd4),
            nn.BatchNorm2d(self.ch4, momentum=0.01),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=2),
        )

        self.drop = nn.Dropout2d(self.drop_p)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(self.ch4 * self.conv4_outshape[0] * self.conv4_outshape[1]+self.model_parameters["n_features"],
                             self.fc_hidden1)  # fully connected layer, output k classes
        self.fc2 = nn.Linear(self.fc_hidden1, self.fc_hidden2)
        self.fc3 = nn.Linear(self.fc_hidden2, 1)  # output = CNN embedding latent variables

    def conv2D_output_size(self, img_size, padding, kernel_size, stride):
        # compute output shape of conv2D
        outshape = (np.floor((img_size[0] + 2 * padding[0] - (kernel_size[0] - 1) - 1) / stride[0] + 1).astype(int),
                    np.floor((img_size[1] + 2 * padding[1] - (kernel_size[1] - 1) - 1) / stride[1] + 1).astype(int))
        return outshape

    def forward(self, x_3d, y):
        # CNNs
        x = self.conv1(x_3d)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)  # flatten the output of conv
        new_x = torch.cat((x, y), 1)

        # FC layers
        x = F.relu(self.fc1(new_x))
        # x = F.dropout(x, p=self.drop_p, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.drop_p, training=self.training)
        x = self.fc3(x)
        return x

class Trainer:

    def __init__(self, model_name, model_path, model_period, model_parameters, training_parameters):

        self.model_name = model_name
        self.model_path = model_path
        self.model_period = model_period
        self.model_parameters = model_parameters
        self.training_parameters = training_parameters

    def get_model(self):

        model = None

        if self.model_name == 'resnet':
            model_conv = torchvision.models.resnet18(pretrained=True)
            for param in model_conv.parameters():
                param.requires_grad = False

            # Parameters of newly constructed modules have requires_grad=True by default
            num_ftrs = model_conv.fc.in_features
            model_conv.fc = nn.Sequential(
                nn.Linear(num_ftrs, 128),
                nn.Dropout(),
                nn.ReLU(),
                nn.Linear(128, 1),
            )
            model = model_conv
        if self.model_name == 'custom_cnn':
            # default input size N*3*224*224
            h, _ = conv_output_shape(self.model_parameters["img_shape"],
                                          kernel_size=5, pad=2)
            h, _ = conv_output_shape(h,kernel_size=4, stride=4, pad=1)
            h, _ = conv_output_shape(h, kernel_size=3, pad=1)
            h, _ = conv_output_shape(h, kernel_size=4, stride=4, pad=1)
            h, _ = conv_output_shape(h, kernel_size=3, pad=1)
            h, _ = conv_output_shape(h, kernel_size=14, stride=14, pad=1)
            model = nn.Sequential(
                nn.Conv2d(3, 32, (5, 5), padding=2),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d((4, 4), padding=1),

                nn.Conv2d(32, 64, (3, 3), padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d((4, 4), padding=1),

                nn.Conv2d(64, 128, (3, 3), padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AvgPool2d((14, 14)),
                Flatten(),
                nn.Linear(h * h * 128, 300),
                nn.Linear(300, 1),
            )
        if self.model_name == 'custom_affine':
            # input size N*n_features
            model = nn.Sequential(
                nn.Linear(self.model_parameters["n_features"], 128),
                nn.Dropout(p=0.5),
                nn.ReLU(),
                nn.Linear(128, 1),
            )
        if self.model_name == 'custom_aggregate_1':
            # input size N*3*224*224, need to pass N*n_features
            model = AggreModelType1(self.model_parameters)

        if self.model_name == 'custom_aggregate_2':
            # input size N*3*224*224, need to pass N*n_features
            model = AggreModelType2(self.model_parameters)

        return model

    def train_fn(self, train_loader, model, criterion, optimizer, device):

        print('\n')
        model.train()
        progress_bar = tqdm(train_loader)
        losses = []

        if self.training_parameters['amp']:
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None

        for sequences, target, _ in progress_bar:
            if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
            else:
                sequences, target = sequences.to(device), target.to(device)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    optimizer.zero_grad()
                    if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                        output = model(sequence, features)
                    else:
                        output = model(sequences)
                    loss = criterion(target, output)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.zero_grad()
                if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                    output = model(sequence, features)
                else:
                    output = model(sequences)
                loss = criterion(target, output)
                loss.backward()
                optimizer.step()

            losses.append(loss.item())
            average_loss = np.mean(losses)
            progress_bar.set_description(f'train_mse: {average_loss:.6f}')

        train_loss = np.mean(losses)
        return train_loss

    def val_fn(self, val_loader, model, criterion, device):

        model.eval()
        progress_bar = tqdm(val_loader)
        losses = []

        with torch.no_grad():
            for sequences, target, _ in progress_bar:
                if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                    sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
                else:
                    sequences, target = sequences.to(device), target.to(device)
                if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                    output = model(sequence, features)
                else:
                    output = model(sequences)
                loss = criterion(target, output)
                losses.append(loss.item())
                average_loss = np.mean(losses)
                progress_bar.set_description(f'val_mse: {average_loss:.6f}')

        val_loss = np.mean(losses)
        return val_loss

    def predict_fn(self, df_test, tst_loader, model, device):

        model.eval()
        progress_bar = tqdm(tst_loader)
        val_predictions = []
        with torch.no_grad():
            for sequences, target, _ in progress_bar:
                if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                    sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
                else:
                    sequences, target = sequences.to(device), target.to(device)
                if self.model_name == "custom_aggregate_1" or self.model_name == "custom_aggregate_2":
                    output = model(sequence, features)
                else:
                    output = model(sequences)
                output = output.detach().cpu().numpy().squeeze().tolist()
                val_predictions += output

        df_test[f'{self.model_name}_predictions'] = val_predictions
        # del val_predictions
        pd.DataFrame.to_csv(df_test, path_or_buf=f'{self.model_name}_{self.model_period}_predictions.csv')

    def train_and_test(self, df_train, df_test, device_code):

        print(f'\n{"-" * 26}\nRunning Model for Training\n{"-" * 26}\n')
        best_score = np.Inf

        train_dataset = FuturesDataset(df=df_train, flip_probability=0., model_name=self.model_name)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_parameters['batch_size'],
            sampler=SequentialSampler(train_dataset),
            pin_memory=True,
            drop_last=False,
            num_workers=self.training_parameters['num_workers'],
        )
        val_dataset = FuturesDataset(df=df_test, flip_probability=0., model_name=self.model_name)
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.training_parameters['batch_size'],
            sampler=SequentialSampler(val_dataset),
            pin_memory=True,
            drop_last=False,
            num_workers=self.training_parameters['num_workers'],
        )
        set_seed(self.training_parameters['random_state'],
                 deterministic_cudnn=self.training_parameters['deterministic_cudnn'])
        device = torch.device(device_code) if torch.cuda.is_available() else torch.device('cpu')
        model = self.get_model()
        model = model.to(device)

        criterion = rmspe_loss
        if self.model_parameters['optimiser'] == "adam":
            optimizer = optim.Adam(
                model.parameters(),
                lr=self.training_parameters['learning_rate'],
                betas=self.training_parameters['betas'],
                weight_decay=self.training_parameters['weight_decay']
            )
        else:
            optimizer = optim.SGD(
                model.parameters(),
                lr=self.training_parameters['learning_rate'],
                weight_decay=self.training_parameters['weight_decay']
            )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=self.training_parameters['reduce_lr_patience'],
            factor=self.training_parameters['reduce_lr_factor'],
            min_lr=self.training_parameters['reduce_lr_min'],
            verbose=True
        )

        early_stopping = False
        summary = {
            'train_loss': [],
            'val_loss': []
        }

        for epoch in range(1, self.training_parameters['epochs'] + 1):

            if early_stopping:
                break
            train_loss = self.train_fn(train_loader, model, criterion, optimizer, device)
            val_loss = self.val_fn(val_loader, model, criterion, device)
            print(f'Epoch {epoch} - Training Loss: {train_loss:.6f} - Validation Loss: {val_loss:.6f}')
            scheduler.step(val_loss)

            best_val_loss = np.min(summary['val_loss']) if len(summary['val_loss']) > 0 else np.inf
            if val_loss < best_val_loss:
                model_path = f'{self.model_path}/{self.model_name}_{self.model_period}.pt'
                torch.save(model.state_dict(), model_path)
                print(
                    f'Saving model to {model_path} (validation loss decreased from {best_val_loss:.6f} to {val_loss:.6f})')

            summary['train_loss'].append(train_loss)
            summary['val_loss'].append(val_loss)

            best_iteration = np.argmin(summary['val_loss']) + 1
            if len(summary['val_loss']) - best_iteration >= self.training_parameters['early_stopping_patience']:
                print(
                    f'Early stopping (validation loss didn\'t increase for {self.training_parameters["early_stopping_patience"]} epochs/steps)')
                print(f'Best validation loss is {np.min(summary["val_loss"]):.6f}')
                early_stopping = True

                draw_learning_curve(
                    training_losses=summary['train_loss'],
                    validation_losses=summary['val_loss'],
                    title=f'{self.model_name} - {self.model_period} Learning Curve',
                    path=f'{self.model_path}/{self.model_name}_{self.model_period}_learning_curve.png'
                )

        print(f"best average train loss {self.model_period}: {np.min(summary['train_loss'])}")
        print(f"best test loss {self.model_period}: {np.min(summary['val_loss'])}")
        if np.min(summary['val_loss']) < best_score:
            best_score = np.min(summary['val_loss'])
        # make prediction
        # model.load_state_dict(torch.load(f'{self.model_path}/{self.model_name}_{self.model_period}.pt'))
        # self.predict_fn(df_test, val_loader, model, device)

        return best_score


def daterange(start_date, end_date):
    for n in range(int((end_date - start_date).days)):
        yield start_date + timedelta(n)


def run_script(start, end, device_code):
    sys.stdout = open(f'./script_log-all-{start}-{end}.txt', 'w')

    print(f'version -----{0}.{2}.{6}')

    training_param = {
        'amp': False,
        'learning_rate': 0.001,
        'momentum': 0.9,
        'betas': (0.9, 0.999),
        'weight_decay': 0,
        'epochs': 200,
        'batch_size': 8,
        'reduce_lr_patience': 5,
        'reduce_lr_factor': 0.1,
        'reduce_lr_min': 0.000001,
        'early_stopping_patience': 20,
        'num_workers': 0,
        'deterministic_cudnn': False,
        'random_state': 42
    }

    model_param = {
        'optimiser': 'adam',
        'img_shape': 240,
        'n_features': 393
    }

    # load dataset
    start_date = start
    end_date = end
    date_list = []
    for single_date in daterange(start_date, end_date):
        date_list.append(single_date.strftime("%Y%m%d"))

    df_train, df_test = read_train_test(date_list)

    # preprocessing
    preprocessing_parameters = {
        'df_train': df_train,
        'df_test': df_test,
        'n_splits': 5,
        'shuffle': True,
        'random_state': 42
    }
    preprocessing_pipeline = PreprocessingPipeline(**preprocessing_parameters)
    train, test = preprocessing_pipeline.transform()

    ### toy dataset###
    # train = train[train['backet_id'] < 20].reset_index()
    # test = test[test['backet_id'] < 20].reset_index()
    ##################

    print(f'Training Set Shape: {train.shape} - Memory Usage: {train.memory_usage().sum() / 1024 ** 2:.2f} MB')
    print(f'Test Set Shape: {test.shape} - Memory Usage: {test.memory_usage().sum() / 1024 ** 2:.2f} MB')

    print(f'\n{"-" * 27}\ntraining the model\n{"-" * 27}')

    for mod_name in ["custom_affine", "custom_cnn", "resnet", "custom_aggregate_1"]:
        # for mod_name in ["custom_aggregate"]:
        cnn1d_parameters = {
            'model_name': f'{mod_name}',
            'model_path': '.',
            'model_period': f'{str(start_date)}',
            'model_parameters': model_param,
            'training_parameters': training_param
        }

        trainer = Trainer(**cnn1d_parameters)
        score = trainer.train_and_test(train, test, device_code=device_code)

        print(f'\n{"-" * 27}\nthe model scores\n{"-" * 27}')
        print(f'{mod_name} val score: {score}')

    print(f'\n{"-" * 27}\nEnd of the Script\n{"-" * 27}')
    sys.stdout.close()

if __name__ == "__main__":
    start_date = date(2021, 1, 8)
    end_date = date(2021, 1, 9)
    run_script(start_date, end_date, device_code='cuda:0')
