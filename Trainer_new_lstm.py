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
import torch.optim as optim
import torchvision
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, SequentialSampler, RandomSampler
from torchvision import transforms
import torch.nn.functional as F
from tqdm import tqdm

data_dir = '../input/data'
features_dir = '../input/pbv'
image_dir = '../input/images'

"""
Read in the dataset of targets.
conduct train-test split . 
"""


def read_train_test(list_of_date, start_minute):
    all_df = pd.DataFrame(columns=["minute", "target", "date"])
    for dt in list_of_date:
        targets = pd.read_csv(f"../input/targets/recur/vol_tradebook-{dt}.csv", usecols=["minute", "volatility"])
        targets.columns = ["minute", "target"]
        targets["date"] = dt
        # get rid of dates with insufficient data
        targets = targets[targets["minute"] > start_minute]
        all_df = pd.concat([all_df, targets])

    all_df = all_df.sort_values(by=["date","minute"])

    train_df, test_df = train_test_split(all_df, train_size=0.8, test_size=0.2, shuffle=False)
    print(f'Our training set has {train_df.shape[0]} rows, '
          f'last bucket: {train_df.iloc[-1]["date"]}, {train_df.iloc[-1]["minute"]}')
    print(f'Our testing set has {test_df.shape[0]} rows, '
          f'first bucket: {test_df.iloc[0]["date"]}, {test_df.iloc[0]["minute"]}')
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# read files by the starting time t
def read_image_by_id(t, dt):
    try:
        in_dir = f"{data_dir}/{dt}/{t}~{t + 240}.npy"
        img = np.load(in_dir)
        return img
    except FileNotFoundError:
        print("image not found, invalid id")


# read files by the starting time t
def read_features_by_id(t, dt):
    try:
        in_dir = f"{features_dir}/agg_features_{dt}.csv"
        all_features = pd.read_csv(in_dir)
        return all_features[all_features["time"] == t]
    except FileNotFoundError:
        print("image not found, invalid id")




class PreprocessingPipeline:

    def __init__(self, df_train, df_test, n_splits, shuffle, random_state):
        self.df_train = df_train.copy(deep=True)
        self.df_test = df_test.copy(deep=True)
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _get_folds(self):
        skf = KFold(n_splits=self.n_splits, shuffle=False)
        for fold, (_, val_idx) in enumerate(skf.split(X=self.df_train), 1):
            self.df_train.loc[val_idx, 'fold'] = fold
        self.df_train['fold'] = self.df_train['fold'].astype(np.uint8)
        # print(f"{self.df_train[self.df_train['fold'] != 4]['minute'].max()}")
        # print(f"{self.df_test[self.df_test['fold'] == 4]['minute'].min()}")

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

    def __init__(self, df, length, gap, is_train=True, flip_probability=0., model_name="aggr_lstm"):
        self.df = df
        self.cur_index = 0
        self.flip_prob = flip_probability
        self.is_train = is_train
        self.length = length
        self.gap = gap
        self.model_name = model_name

    def __len__(self):
        return len(self.df)

    # read files and make it a video
    def read_video_by_time(self, t, date, transform):
        list_of_img = []
        # print(f'starting time: {t}, ending time: {t + (self.length-1) * self.gap + 240}')
        for i in range(self.length):
            image = Image.fromarray(read_image_by_id(t + i * self.gap, date))
            if transform is not None:
                image = transform(image)
            list_of_img.append(image)

        return torch.stack(list_of_img, dim=0)

    def read_features_array_by_time(self, t, date):
        in_dir = f"{features_dir}/agg_features_{date}.csv"
        all_features = pd.read_csv(in_dir)
        list_of_img = []
        # print(f'starting time: {t}, ending time: {t + (self.length-1) * self.gap + 240}')
        for i in range(self.length):
            feature = all_features[all_features["time"] == (t + i * self.gap)]
            feature = feature.loc[:, feature.columns != 'time']
            image = torch.as_tensor(feature.to_numpy()).float()
            list_of_img.append(image.reshape((1, -1)))

        return list_of_img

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
        minute = int(sample['minute'])
        # calculate starting second
        second_start = minute * 60 - (self.length - 1) * self.gap - 240

        if self.model_name == "resnet_lstm":
            preprocess = transforms.Compose([
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.0048207, 0.00484838, 0.00234422], std=[0.11852977, 0.1181781, 0.0595589]),
            ])
        else:
            preprocess = transforms.Compose([
                # transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.0048207, 0.00484838, 0.00234422], std=[0.11852977, 0.1181781, 0.0595589]),
            ])

        # print(f'loading in {minute}')
        sequence = self.read_video_by_time(second_start, sample["date"], preprocess)
        feature_vector = self.read_features_array_by_time(second_start, sample["date"])

        if self.is_train:
            target = sample['target']
            target = torch.as_tensor(target).reshape((-1))
        else:
            target = torch.as_tensor(0.0)

        if self.model_name == "aggr_lstm":
            return (sequence, torch.cat(feature_vector, 0)), target.float(), idx

        return sequence, target.float(), idx


class Flatten(nn.Module):
    def forward(self, x):
        # print(x.shape)
        return self.flatten(x)

    def flatten(self, x):
        N = x.shape[0]  # read in N, C, H, W
        return x.view(N, -1)  # "flatten" the C * H * W values into a single vector per image


## model from https://github.com/HHTseng/video-classification/blob/master/CRNN/functions.py
## ------------------------ CRNN module ---------------------- ##

def conv2D_output_size(img_size, padding, kernel_size, stride):
    # compute output shape of conv2D
    outshape = (np.floor((img_size[0] + 2 * padding[0] - (kernel_size[0] - 1) - 1) / stride[0] + 1).astype(int),
                np.floor((img_size[1] + 2 * padding[1] - (kernel_size[1] - 1) - 1) / stride[1] + 1).astype(int))
    return outshape


# 2D CNN encoder train from scratch (no transfer learning)
class EncoderCNN(nn.Module):
    def __init__(self, img_x=240, img_y=240, fc_hidden1=512, fc_hidden2=512, drop_p=0.3, CNN_embed_dim=300, feature_vector_dim=393):
        super(EncoderCNN, self).__init__()

        self.img_x = img_x
        self.img_y = img_y
        self.CNN_embed_dim = CNN_embed_dim
        self.model_name = "EncoderCNN"
        self.feature_vec_dim = feature_vector_dim

        # CNN architechtures
        self.ch1, self.ch2, self.ch3, self.ch4 = 32, 64, 128, 256
        self.k1, self.k2, self.k3, self.k4 = (5, 5), (3, 3), (3, 3), (3, 3)  # 2d kernal size
        self.s1, self.s2, self.s3, self.s4 = (2, 2), (2, 2), (2, 2), (2, 2)  # 2d strides
        self.pd1, self.pd2, self.pd3, self.pd4 = (0, 0), (0, 0), (0, 0), (0, 0)  # 2d padding

        # conv2D output shapes
        self.conv1_outshape = conv2D_output_size((self.img_x, self.img_y), self.pd1, self.k1,
                                                 self.s1)  # Conv1 output shape
        self.conv2_outshape = conv2D_output_size(self.conv1_outshape, self.pd2, self.k2, self.s2)
        self.conv3_outshape = conv2D_output_size(self.conv2_outshape, self.pd3, self.k3, self.s3)
        self.conv4_outshape = conv2D_output_size(self.conv3_outshape, self.pd4, self.k4, self.s4)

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
        self.fc1 = nn.Linear(self.ch4 * self.conv4_outshape[0] * self.conv4_outshape[1],
                             self.fc_hidden1)  # fully connected layer, output k classes
        self.fc2 = nn.Linear(self.fc_hidden1, self.fc_hidden2)
        self.fc3 = nn.Linear(self.fc_hidden2, self.CNN_embed_dim)  # output = CNN embedding latent variables

    def forward(self, x_3d):
        cnn_embed_seq = []
        for t in range(x_3d.size(1)):
            # CNNs
            x = self.conv1(x_3d[:, t, :, :, :])
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = x.view(x.size(0), -1)  # flatten the output of conv

            # FC layers
            x = F.relu(self.fc1(x))
            # x = F.dropout(x, p=self.drop_p, training=self.training)
            x = F.relu(self.fc2(x))
            x = F.dropout(x, p=self.drop_p, training=self.training)
            x = self.fc3(x)
            cnn_embed_seq.append(x)

        # swap time and sample dim such that (sample dim, time dim, CNN latent dim)
        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=0).transpose_(0, 1)
        # cnn_embed_seq: shape=(batch, time_step, input_size)

        return cnn_embed_seq

# 2D CNN encoder train from scratch (no transfer learning)
class EncoderCNNAggr(nn.Module):
    def __init__(self, img_x=240, img_y=240, fc_hidden1=512, fc_hidden2=512, drop_p=0.3, CNN_embed_dim=300, feature_vector_dim=393):
        super(EncoderCNNAggr, self).__init__()

        self.img_x = img_x
        self.img_y = img_y
        self.CNN_embed_dim = CNN_embed_dim
        self.model_name = "EncoderCNNAggr"
        self.feature_vec_dim = feature_vector_dim

        # CNN architechtures
        self.ch1, self.ch2, self.ch3, self.ch4 = 32, 64, 128, 256
        self.k1, self.k2, self.k3, self.k4 = (5, 5), (3, 3), (3, 3), (3, 3)  # 2d kernal size
        self.s1, self.s2, self.s3, self.s4 = (2, 2), (2, 2), (2, 2), (2, 2)  # 2d strides
        self.pd1, self.pd2, self.pd3, self.pd4 = (0, 0), (0, 0), (0, 0), (0, 0)  # 2d padding

        # conv2D output shapes
        self.conv1_outshape = conv2D_output_size((self.img_x, self.img_y), self.pd1, self.k1,
                                                 self.s1)  # Conv1 output shape
        self.conv2_outshape = conv2D_output_size(self.conv1_outshape, self.pd2, self.k2, self.s2)
        self.conv3_outshape = conv2D_output_size(self.conv2_outshape, self.pd3, self.k3, self.s3)
        self.conv4_outshape = conv2D_output_size(self.conv3_outshape, self.pd4, self.k4, self.s4)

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

        self.drop = nn.Dropout2d(self.drop_p)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(self.ch3 * self.conv3_outshape[0] * self.conv3_outshape[1] + feature_vector_dim,
                             self.fc_hidden1)  # fully connected layer, output k classes
        self.fc2 = nn.Linear(self.fc_hidden1, self.CNN_embed_dim)  # output = CNN embedding latent variables

    def forward(self, x_3d, y_3d):
        cnn_embed_seq = []
        for t in range(x_3d.size(1)):
            # CNNs
            x = self.conv1(x_3d[:, t, :, :, :])
            x = self.conv2(x)
            x = self.conv3(x)
            x = x.view(x.size(0), -1)  # flatten the output of conv

            # FC layers
            x = torch.cat((x, y_3d[:, t, :]), 1)
            x = F.relu(self.fc1(x))
            x = F.dropout(x, p=self.drop_p, training=self.training)
            x = self.fc2(x)
            cnn_embed_seq.append(x)

        # swap time and sample dim such that (sample dim, time dim, CNN latent dim)
        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=0).transpose_(0, 1)
        # cnn_embed_seq: shape=(batch, time_step, input_size)

        return cnn_embed_seq


# 2D CNN encoder using ResNet-152 pretrained
class ResCNNEncoder(nn.Module):
    def __init__(self, img_x=224, img_y=224, fc_hidden1=512, fc_hidden2=512, drop_p=0.3, CNN_embed_dim=300, feature_vector_dim=393):
        """Load the pretrained ResNet-152 and replace top fc layer."""
        super(ResCNNEncoder, self).__init__()

        self.model_name = "EncoderCNNResNet"
        self.feature_vec_dim = feature_vector_dim

        self.fc_hidden1, self.fc_hidden2 = fc_hidden1, fc_hidden2
        self.drop_p = drop_p

        resnet = torchvision.models.resnet18(pretrained=True)
        modules = list(resnet.children())[:-1]  # delete the last fc layer.
        self.resnet = nn.Sequential(*modules)
        self.fc1 = nn.Linear(resnet.fc.in_features, fc_hidden1)
        self.bn1 = nn.BatchNorm1d(fc_hidden1, momentum=0.01)
        self.fc2 = nn.Linear(fc_hidden1, fc_hidden2)
        self.bn2 = nn.BatchNorm1d(fc_hidden2, momentum=0.01)
        self.fc3 = nn.Linear(fc_hidden2, CNN_embed_dim)

    def forward(self, x_3d):
        cnn_embed_seq = []
        for t in range(x_3d.size(1)):
            # ResNet CNN
            with torch.no_grad():
                x = self.resnet(x_3d[:, t, :, :, :])  # ResNet
                x = x.view(x.size(0), -1)  # flatten output of conv

            # FC layers
            x = self.bn1(self.fc1(x))
            x = F.relu(x)
            x = self.bn2(self.fc2(x))
            x = F.relu(x)
            x = F.dropout(x, p=self.drop_p, training=self.training)
            x = self.fc3(x)

            cnn_embed_seq.append(x)

        # swap time and sample dim such that (sample dim, time dim, CNN latent dim)
        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=0).transpose_(0, 1)
        # cnn_embed_seq: shape=(batch, time_step, input_size)

        return cnn_embed_seq


class DecoderRNN(nn.Module):
    def __init__(self, CNN_embed_dim=300, feature_size=393, h_RNN_layers=3, h_RNN=256, h_FC_dim=128, drop_p=0.3, num_classes=1):
        super(DecoderRNN, self).__init__()

        self.RNN_input_size = CNN_embed_dim
        self.h_RNN_layers = h_RNN_layers  # RNN hidden layers
        self.h_RNN = h_RNN  # RNN hidden nodes
        self.h_FC_dim = h_FC_dim
        self.drop_p = drop_p
        self.num_classes = num_classes

        self.LSTM = nn.LSTM(
            input_size=self.RNN_input_size,
            hidden_size=self.h_RNN,
            num_layers=h_RNN_layers,
            batch_first=True,  # input & output will has batch size as 1s dimension. e.g. (batch, time_step, input_size)
        )

        self.fc1 = nn.Linear(self.h_RNN, self.h_FC_dim)
        self.fc2 = nn.Linear(self.h_FC_dim, self.num_classes)

        self.model_name = "DecoderRNN"

    def forward(self, x_RNN):
        self.LSTM.flatten_parameters()
        RNN_out, (h_n, h_c) = self.LSTM(x_RNN, None)
        """ h_n shape (n_layers, batch, hidden_size), h_c shape (n_layers, batch, hidden_size) """
        """ None represents zero initial hidden state. RNN_out has shape=(batch, time_step, output_size) """

        # FC layers
        x = self.fc1(RNN_out[:, -1, :])  # choose RNN_out at the last time step
        x = F.relu(x)
        x = F.dropout(x, p=self.drop_p, training=self.training)
        x = self.fc2(x)

        return x

class DecoderRNNAggr(nn.Module):
    def __init__(self, CNN_embed_dim=300, feature_size=393, h_RNN_layers=3, h_RNN=256, h_FC_dim=128, drop_p=0.3, num_classes=1):
        super(DecoderRNNAggr, self).__init__()

        self.RNN_input_size = CNN_embed_dim
        self.RNN_feature_size = feature_size
        self.h_RNN_layers = h_RNN_layers  # RNN hidden layers
        self.h_RNN = h_RNN  # RNN hidden nodes
        self.h_FC_dim = h_FC_dim
        self.drop_p = drop_p
        self.num_classes = num_classes

        self.LSTM = nn.LSTM(
            input_size=self.RNN_input_size,
            hidden_size=self.h_RNN,
            num_layers=h_RNN_layers,
            batch_first=True,  # input & output will has batch size as 1s dimension. e.g. (batch, time_step, input_size)
        )

        self.fc1 = nn.Linear(self.h_RNN, self.h_FC_dim)
        self.fc2 = nn.Linear(self.h_FC_dim, self.num_classes)

        self.model_name = "DecoderRNNAggr"

    def forward(self, x_RNN):
        self.LSTM.flatten_parameters()
        RNN_out, (h_n, h_c) = self.LSTM(x_RNN, None)
        """ h_n shape (n_layers, batch, hidden_size), h_c shape (n_layers, batch, hidden_size) """
        """ None represents zero initial hidden state. RNN_out has shape=(batch, time_step, output_size) """

        # FC layers
        x = self.fc1(RNN_out[:, -1, :])  # choose RNN_out at the last time step
        x = F.relu(x)
        x = F.dropout(x, p=self.drop_p, training=self.training)
        x = self.fc2(x)

        return x


## ---------------------- end of CRNN module ---------------------- ##

class Trainer:

    def __init__(self, model_name, model_path, model_period, encoder_parameters, decoder_parameters, training_parameters):

        self.model_name = model_name
        self.model_path = model_path
        self.model_period = model_period
        self.encoder_parameters = encoder_parameters
        self.decoder_parameters = decoder_parameters
        self.training_parameters = training_parameters

    def get_model(self):
        # input size N*3*224*224, need to pass N*n_features
        if self.model_name == "resnetLSTM":
            encoder = ResCNNEncoder(**self.encoder_parameters)
        elif self.model_name == "aggr_lstm":
            encoder = EncoderCNNAggr(**self.encoder_parameters)
        else:
            encoder = EncoderCNN(**self.encoder_parameters)

        if self.model_name == "aggr_lstm":
            decoder = DecoderRNNAggr(**self.decoder_parameters)
        else:
            decoder = DecoderRNN(**self.decoder_parameters)

        return (encoder, decoder)

    def train_fn(self, train_loader, model, criterion, optimizer, device):

        print('\n')
        cnn_encoder, rnn_decoder = model
        cnn_encoder.train()
        rnn_decoder.train()
        progress_bar = tqdm(train_loader)
        losses = []

        if self.training_parameters['amp']:
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None

        for sequences, target, _ in progress_bar:
            if self.model_name == "aggr_lstm":
                sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
            else:
                sequences, target = sequences.to(device), target.to(device)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    optimizer.zero_grad()
                    if self.model_name == "aggr_lstm":
                        output = rnn_decoder(cnn_encoder(sequence, features))
                    else:
                        output = rnn_decoder(cnn_encoder(sequences))
                    loss = criterion(target, output)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.zero_grad()
                if self.model_name == "aggr_lstm":
                    output = rnn_decoder(cnn_encoder(sequence, features))
                else:
                    output = rnn_decoder(cnn_encoder(sequences))
                loss = criterion(target, output)
                loss.backward()
                optimizer.step()

            losses.append(loss.item())
            average_loss = np.mean(losses)
            progress_bar.set_description(f'train_mse: {average_loss:.6f}')

        train_loss = np.mean(losses)
        return train_loss

    def val_fn(self, val_loader, model, criterion, device):

        cnn_encoder, rnn_decoder = model
        cnn_encoder.eval()
        rnn_decoder.eval()
        progress_bar = tqdm(val_loader)
        losses = []

        with torch.no_grad():
            for sequences, target, _ in progress_bar:
                if self.model_name == "aggr_lstm":
                    sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
                else:
                    sequences, target = sequences.to(device), target.to(device)

                if self.model_name == "aggr_lstm":
                    output = rnn_decoder(cnn_encoder(sequence, features))
                else:
                    output = rnn_decoder(cnn_encoder(sequences))
                loss = criterion(target, output)
                losses.append(loss.item())
                average_loss = np.mean(losses)
                progress_bar.set_description(f'val_mse: {average_loss:.6f}')

        val_loss = np.mean(losses)
        return val_loss

    def predict_fn(self, df_test, val_loader, model, device):

        cnn_encoder, rnn_decoder = model
        cnn_encoder.eval()
        rnn_decoder.eval()
        progress_bar = tqdm(val_loader)
        val_predictions = []

        with torch.no_grad():
            for sequences, target, _ in progress_bar:
                if self.model_name == "aggr_lstm":
                    sequence, features, target = sequences[0].to(device), sequences[1].to(device), target.to(device)
                else:
                    sequences, target = sequences.to(device), target.to(device)

                if self.model_name == "aggr_lstm":
                    output = rnn_decoder(cnn_encoder(sequence, features))
                else:
                    output = rnn_decoder(cnn_encoder(sequences))
                output = output.detach().cpu().numpy().squeeze().tolist()
                val_predictions += output

        df_test[f'{self.model_name}_predictions'] = val_predictions
        # del val_predictions
        pd.DataFrame.to_csv(df_test, path_or_buf=f'{self.model_name}_{self.model_period}_predictions.csv')


    def train_and_test(self, df_train, df_test, device_code):

        print(f'\n{"-" * 26}\nRunning Model for Training\n{"-" * 26}\n')
        best_score = np.Inf
        # for fold in sorted(df_train['fold'].unique()):

        # print(f'\nFold {fold}\n{"-" * 6}')

        train_dataset = FuturesDataset(df=df_train,
                                       length=self.training_parameters['length'],
                                       gap=self.training_parameters['gap'],
                                       flip_probability=0., model_name=self.model_name)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_parameters['batch_size'],
            sampler=SequentialSampler(train_dataset),
            pin_memory=True,
            drop_last=False,
            num_workers=self.training_parameters['num_workers'],
        )
        val_dataset = FuturesDataset(df=df_test,
                                       length=self.training_parameters['length'],
                                       gap=self.training_parameters['gap'],
                                       flip_probability=0., model_name=self.model_name)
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
        cnn, rnn = self.get_model()
        cnn, rnn = cnn.to(device), rnn.to(device)
        model = (cnn, rnn)
        crnn_params = list(cnn.parameters()) + list(rnn.parameters())
        criterion = rmspe_loss
        if self.training_parameters['optimiser'] == "adam":
            optimizer = optim.Adam(
                crnn_params,
                lr=self.training_parameters['learning_rate'],
                betas=self.training_parameters['betas'],
                weight_decay=self.training_parameters['weight_decay']
            )
        else:
            optimizer = optim.SGD(
                crnn_params,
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
                model_path = f'{self.model_path}/{cnn.model_name}_{self.model_period}.pt'
                torch.save(cnn.state_dict(), model_path)
                model_path = f'{self.model_path}/{rnn.model_name}_{self.model_period}.pt'
                torch.save(rnn.state_dict(), model_path)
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
                    title=f'{self.model_name} - Fold {4} Learning Curve',
                    path=f'{self.model_path}/{self.model_name}_fold{4}_learning_curve.png'
                )

        print(f"best train loss fold-{4}: {np.min(summary['train_loss'])}")
        print(f"best val loss fold-{4}: {np.min(summary['val_loss'])}")
        if np.min(summary['val_loss']) < best_score:
            best_score = np.min(summary['val_loss'])

        # make prediction
        # cnn.load_state_dict(torch.load(f'{self.model_path}/{cnn.model_name}_{self.model_period}.pt'))
        # rnn.load_state_dict(torch.load(f'{self.model_path}/{rnn.model_name}_{self.model_period}.pt'))
        # model = (cnn, rnn)
        # self.predict_fn(df_test, val_loader, model, device)
        return best_score

    def test(self, df_test, df_train):

        print(f'\n{"-" * 27}\nRunning Model for prediction\n{"-" * 27}')

        for fold in sorted(df_train['fold'].unique()):
            val_dataset = FuturesDataset(df=df_test,
                                           length=self.training_parameters['length'],
                                           gap=self.training_parameters['gap'],
                                           is_train=False, flip_probability=0.)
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
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            encoder_cnn, decoder_rnn = self.get_model()
            encoder_cnn.load_state_dict(torch.load(f'{self.model_path}/EncoderCNN_fold{fold}.pt'))
            encoder_cnn.to(device)
            encoder_cnn.eval()
            decoder_rnn.load_state_dict(torch.load(f'{self.model_path}/DecoderRNN_fold{fold}.pt'))
            decoder_rnn.to(device)
            decoder_rnn.eval()
            val_predictions = []
            with torch.no_grad():
                for sequences, _, _ in val_loader:
                    sequences = sequences.to(device)
                    output = decoder_rnn(encoder_cnn(sequences))
                    output = output.detach().cpu().numpy().squeeze().tolist()
                    val_predictions += output

            # print(val_predictions)

            df_test[f'{self.model_name}_fold{fold}_predictions'] = val_predictions

            del val_dataset, val_loader, val_predictions, encoder_cnn, decoder_rnn

        pd.DataFrame.to_csv(df_test, path_or_buf=f'{self.model_name}_predictions.csv')


def daterange(start_date, end_date):
    for n in range(int((end_date - start_date).days)):
        yield start_date + timedelta(n)

def run_script(start, end, device_code):
    sys.stdout = open(f'./script_log-rcnn-{start}-{end}.txt', 'w')

    print(f'version -----{0}.{3}.{2}')

    training_param = {
        'amp': False,
        'learning_rate': 0.001,
        'momentum': 0.9,
        'betas': (0.9, 0.999),
        'weight_decay': 0,
        'epochs': 50,
        'batch_size': 8,
        'reduce_lr_patience': 5,
        'reduce_lr_factor': 0.1,
        'reduce_lr_min': 0.000001,
        'early_stopping_patience': 20,
        'num_workers': 0,
        'deterministic_cudnn': False,
        'random_state': 42,
        'optimiser': 'adam',
        'length': 97,
        'gap': 10
    }

    encoder_param = {
        'img_x': 240,
        'img_y': 240,
        'fc_hidden1': 512,
        'fc_hidden2': 512,
        'drop_p': 0.3,
        'CNN_embed_dim': 300,
        'feature_vector_dim': 393
    }

    decoder_param = {
        'CNN_embed_dim': 300,
        'feature_size': 393,
        'h_RNN_layers': 3,
        'h_RNN': 256,
        'h_FC_dim': 128,
        'drop_p': 0.3,
        'num_classes': 1
    }

    # load dataset
    start_date = start
    end_date = end
    start_minute = 20
    date_list = []
    for single_date in daterange(start_date, end_date):
        date_list.append(single_date.strftime("%Y%m%d"))

    df_train, df_test = read_train_test(date_list, start_minute)

    # preprocessing
    preprocessing_parameters = {
        'df_train': df_train,
        'df_test': df_test,
        'n_splits': 5,
        'shuffle': False,
        'random_state': 42
    }
    preprocessing_pipeline = PreprocessingPipeline(**preprocessing_parameters)
    train, test = preprocessing_pipeline.transform()

    ### toy dataset###
    # train = train[train['minute'] < 100].reset_index()
    # test = test[test['minute'] < 100].reset_index()
    ##################

    print(f'Training Set Shape: {train.shape} - Memory Usage: {train.memory_usage().sum() / 1024 ** 2:.2f} MB')
    print(f'Test Set Shape: {test.shape} - Memory Usage: {test.memory_usage().sum() / 1024 ** 2:.2f} MB')

    print(f'\n{"-" * 27}\ntraining the model\n{"-" * 27}')

    for mod_name in ["aggr_lstm", "resnetLSTM"]:

        cnn1d_parameters = {
            'model_name': mod_name,
            'model_path': '.',
            'model_period': f"{str(start_date)}",
            'encoder_parameters': encoder_param,
            'decoder_parameters': decoder_param,
            'training_parameters': training_param
        }

        trainer = Trainer(**cnn1d_parameters)
        score = trainer.train_and_test(train, test, device_code)

        print(f'\n{"-" * 27}\nthe model {mod_name} scores\n{"-" * 27}')
        print(f'model val score: {score}')

    print(f'\n{"-" * 27}\nEnd of the Script\n{"-" * 27}')
    sys.stdout.close()


if __name__ == "__main__":
    start_date = date(2021, 1, 8)
    end_date = date(2021, 1, 9)
    run_script(start_date, end_date, device_code='cuda:0')
