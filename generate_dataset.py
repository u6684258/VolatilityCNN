import os
from datetime import date as dt
from datetime import timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gc
from joblib import Parallel, delayed


def generate_ord_dataset(date):
    df_ord = pd.read_csv(f"../raw_data/BTCUSDT/BTCUSDT_S_DEPTH/BTCUSDT_S_DEPTH_{date}.csv")
    df_ord['ts'] = pd.to_datetime(df_ord['ts'], unit='ms').dt.round('1s')
    df_ord.drop_duplicates(['ts'], keep='last', inplace=True)
    df_ord.rename({"ts": "time"}, axis='columns', inplace=True)
    df_ord = df_ord.drop(columns=["symbol", "last_update_id"])
    remove = False
    df_ord.reset_index(drop=True, inplace=True)
    if df_ord.loc[0, "time"].strftime('%H:%M:%S') != "00:00:00":
        remove = True
        to_insert = df_ord.iloc[0, :].copy(deep=True)
        to_insert["time"] = to_insert["time"].replace(hour=0, minute=0, second=0)
        df_ord = df_ord.append(to_insert, ignore_index=True)
        df_ord = df_ord.sort_values(by='time')
        df_ord.reset_index(drop=True, inplace=True)
    df_ord['seconds'] = (df_ord['time'] - df_ord['time'].iloc[0]).dt.total_seconds().astype(int)
    if remove:
        df_ord.drop(index=0, inplace=True)
        df_ord.index = df_ord.index - 1

    df_dummy = pd.DataFrame(range(0, 86400), columns=["seconds"])
    df_ord = pd.merge(df_dummy, df_ord, on="seconds", how="left")
    df_ord['time'] = pd.date_range(date, periods=len(df_ord), freq='S')
    df_ord.insert(loc=0, column='minute', value=(df_ord.index / 60).astype(int))
    df_ord.insert(loc=0, column='backet_id', value=(df_ord.index / 300).astype(int))
    #     df_ord = df_ord[df_ord["time"].notna()]
    #     print(f"orderbook dataset shape: {df_ord.shape}")
    col_temp = df_ord.columns
    df_ord.columns = range(0, 84)

    price_cols = ['bp20', 'bp19', 'bp18', 'bp17', 'bp16', 'bp15', 'bp14', 'bp13', 'bp12', 'bp11',
                  'bp10', 'bp9', 'bp8', 'bp7', 'bp6', 'bp5', 'bp4', 'bp3', 'bp2', 'bp1',
                  'ap1', 'ap2', 'ap3', 'ap4', 'ap5', 'ap6', 'ap7', 'ap8', 'ap9', 'ap10',
                  'ap11', 'ap12', 'ap13', 'ap14', 'ap15', 'ap16', 'ap17', 'ap18', 'ap19', 'ap20']

    size_cols = ['bs20', 'bs19', 'bs18', 'bs17', 'bs16', 'bs15', 'bs14', 'bs13', 'bs12', 'bs11',
                 'bs10', 'bs9', 'bs8', 'bs7', 'bs6', 'bs5', 'bs4', 'bs3', 'bs2', 'bs1',
                 'as1', 'as2', 'as3', 'as4', 'as5', 'as6', 'as7', 'as8', 'as9', 'as10',
                 'as11', 'as12', 'as13', 'as14', 'as15', 'as16', 'as17', 'as18', 'as19', 'as20']

    ### code reference: https://www.kaggle.com/praanj/limit-orderbook-visualizer-plotly
    # Ask already followed natural order
    dfAskPrices = df_ord.loc[:, range(44, 84, 2)]
    dfAskVolumes = df_ord.loc[:, range(45, 84, 2)]

    # Bid follows reversed natural order
    dfBidPrices = df_ord.loc[:, range(4, 44, 2)]
    dfBidVolumes = df_ord.loc[:, range(5, 44, 2)]

    # Reverse Bid price and volumnes to make them follow natural order
    dfBidPrices = dfBidPrices[dfBidPrices.columns[::-1]]
    dfBidVolumes = dfBidVolumes[dfBidVolumes.columns[::-1]]

    # Concatenate Bid and Ask together to form complete orderbook picture
    dfPrices = dfBidPrices.join(dfAskPrices, how='outer')
    dfVolumnes = dfBidVolumes.join(dfAskVolumes, how='outer')

    # merge everything back together
    df_ord.columns = col_temp
    dfPrices.columns = price_cols
    dfVolumnes.columns = size_cols

    dfPrices = pd.merge(df_ord.loc[:, ['minute', 'seconds', 'time']], dfPrices, left_index=True, right_index=True)
    df_norm = pd.merge(dfPrices, dfVolumnes, left_index=True, right_index=True)
    df_norm.loc[:, price_cols] = df_norm.loc[:, price_cols].fillna(method='bfill')
    df_norm.loc[:, price_cols] = df_norm.loc[:, price_cols].fillna(method='ffill')
    df_norm.loc[:, size_cols] = df_norm.loc[:, size_cols].fillna(0)
    return df_norm


def generate_trd_dataset(date):
    df_trd = pd.read_csv(f"../raw_data/BTCUSDT/BTCUSDT-trades/BTCUSDT-trades-{date[:4]}-{date[4:6]}-{date[6:8]}.csv",
                         names=['trade Id', 'price', 'qty', 'quoteQty', 'time', 'isBuyerMaker'])
    # df_trd = df_trd[df_trd["time"] > 1635552000190]
    # format time period to 'second'
    df_trd['time'] = pd.to_datetime(df_trd['time'], unit='ms').dt.round('1s')
    df_trd = df_trd.drop(columns=["trade Id"])
    df_trd["weight"] = df_trd["price"] * df_trd["qty"]
    df_trd["direction"] = df_trd["isBuyerMaker"].replace({True: 1, False: -1})
    df_trd["direction"] = df_trd["direction"] * df_trd["qty"]
    # Weighted average price per second
    df_trd_temp = pd.DataFrame(df_trd.groupby("time").sum()["weight"] / df_trd.groupby("time").sum()["qty"],
                               columns=["price"])
    # total trade quantity per second
    df_trd_temp["size"] = df_trd.groupby("time").sum()["qty"]
    # trade count per second
    df_trd_temp["count"] = df_trd.groupby("time").size()
    # weighted trade direction per second
    df_trd_temp["buyer"] = df_trd.groupby("time").sum()["direction"]
    df_trd_temp.loc[df_trd_temp["buyer"] < 0, "buyer"] = -1
    df_trd_temp.loc[df_trd_temp["buyer"] >= 0, "buyer"] = 1
    df_trd_temp["buyer"] = df_trd_temp["buyer"].replace({1: True, -1: False})
    df_trd_temp.reset_index(inplace=True)

    # fill the trade book to 300 seconds
    remove = False
    if df_trd_temp.loc[0, "time"].strftime('%H:%M:%S') != "00:00:00":
        remove = True
        to_insert = df_trd_temp.iloc[0 , :].copy(deep=True)
        to_insert["time"] = to_insert["time"].replace(hour=0, minute=0, second=0)
        df_trd_temp = df_trd_temp.append(to_insert, ignore_index=True)
        df_trd_temp = df_trd_temp.sort_values(by='time')
        df_trd_temp.reset_index(drop=True, inplace=True)
    df_trd_temp['seconds'] = (df_trd_temp['time'] - df_trd_temp['time'].iloc[0]).dt.total_seconds().astype(int)
    if remove:
        df_trd_temp.drop(index=0, inplace=True)
        df_trd_temp.index = df_trd_temp.index - 1

    df_dummy = pd.DataFrame(range(0, 86400), columns=["seconds"])
    df_trd_temp = pd.merge(df_dummy, df_trd_temp, on="seconds", how="left")
    df_trd_temp['time'] = pd.date_range(date, periods=len(df_trd_temp), freq='S')
    df_trd_temp['minute'] = (df_trd_temp.index / 60).astype(int)
    df_trd_temp['backet_id'] = (df_trd_temp.index / 300).astype(int)
    df_trd_temp['price'] = df_trd_temp['price'].fillna(method='bfill')
    df_trd_temp['price'] = df_trd_temp['price'].fillna(method='ffill')
    df_trd_temp.loc[:, ['size', 'count']] = df_trd_temp.loc[:, ['size', 'count']].fillna(0)
    df_trd_temp['buyer'] = df_trd_temp['buyer'].fillna(False)
    df_trd_temp['price'] = df_trd_temp['price'].round(2)

    return df_trd_temp


def vol_tradebook_recur(trd_data, date):
    book_size = np.max(trd_data["minute"])
    vol_data = trd_data.loc[:, ['minute', 'seconds', 'time', 'price']].reset_index(drop=True)
    volatility = pd.DataFrame(np.arange(book_size + 1), columns=["minute"])
    vol_data["log_wap"] = np.log(vol_data["price"])
    vol_data["log_return"] = np.square(vol_data.groupby(["minute"])['log_wap'].diff().fillna(0))
    volatilities = vol_data.groupby(["minute"])['log_return'].sum().reset_index()
    volatilities["volatility"] = (np.sqrt(volatilities["log_return"]) * 1e3).round(4)
    volatilities.drop(columns=["log_return"], inplace=True)
    # volatilities["historical_volatility"] = vol_predict_naive_recur(trd_data)
    volatilities.to_csv(f"../input/targets/recur/vol_tradebook-{date}.csv")
    return volatilities


def vol_tradebook(trd_data, date):
    book_size = np.max(trd_data["backet_id"])
    vol_data = trd_data.loc[
        lambda df: df["seconds"] % 300 >= 240, ['backet_id', 'seconds', 'time', 'price']].reset_index(drop=True)
    volatility = pd.DataFrame(np.arange(book_size + 1), columns=["backet_id"])
    vol_data["log_wap"] = np.log(vol_data["price"])
    vol_data["log_return"] = np.square(vol_data.groupby(["backet_id"])['log_wap'].diff().fillna(0))
    volatilities = vol_data.groupby(["backet_id"])['log_return'].sum().reset_index()
    volatilities["log_return"] = (np.sqrt(volatilities["log_return"]) * 1e3).round(6)
    volatilities["historical_volatility"] = vol_predict_naive(trd_data)
    volatilities.to_csv(f"../input/targets/vol_tradebook-{date}.csv")
    return volatilities


def vol_predict_naive(trd_data):
    book_size = np.max(trd_data["backet_id"])
    vol_data = trd_data.loc[
        lambda df: df["seconds"] % 300 < 240, ['backet_id', 'seconds', 'time', 'price']].reset_index(drop=True)
    vol_data = vol_data.loc[
        lambda df: df["seconds"] % 300 >= 180, ['backet_id', 'seconds', 'time', 'price']].reset_index(drop=True)
    volatility = pd.DataFrame(np.arange(book_size + 1), columns=["backet_id"])
    vol_data["log_wap"] = np.log(vol_data["price"])
    vol_data["log_return"] = np.square(vol_data.groupby(["backet_id"])['log_wap'].diff().fillna(0))
    volatilities = vol_data.groupby(["backet_id"])['log_return'].sum().reset_index()
    volatilities["historical_volatility"] = (np.sqrt(volatilities["log_return"]) * 1e3).round(4)
    return volatilities["historical_volatility"]

# def vol_predict_naive_recur(trd_data, duration=1200):
#     def historical_vol(series):
#         return np.sqrt(np.square(series.diff().fillna(0)).sum()).round(6)
#     vol_data = np.log(trd_data.loc[:, 'price'].reset_index(drop=True))
#     volatilities = vol_data.rolling(duration).apply(historical_vol)
#     return volatilities


square_size = 2


def plot_tradebook(trd_backet_df, is_buyer, max_s, unit, time):
    df = pd.DataFrame(np.arange(time[0], time[1]), columns=['seconds'])

    # obtain bucket data
    trd_backet_df = trd_backet_df[trd_backet_df["seconds"].between(time[0], time[1])]
    # obtain y-axis range
    max_p = trd_backet_df.reset_index().loc[0, 'price'] + 120 * unit
    min_p = trd_backet_df.reset_index().loc[0, 'price'] - 120 * unit

    trd_backet_df = trd_backet_df[trd_backet_df["buyer"] == is_buyer]
    df = pd.merge(df, trd_backet_df, on=['seconds'], how='left')
    # assume no trade at empty seconds.
    df.fillna(0, inplace=True)
    # remove points outside the range
    df.loc[~df['price'].between(min_p, max_p), 'size'] = 0

    idx = np.arange(0, 240)

    img = np.zeros((240, 240))

    def make_square(t, p, s, n):
        image = np.zeros(240 * 240)
        for i in np.array(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))).T.reshape((-1, 2)):
            df = np.array([p - i[0], t - i[1], s]).T.astype(int)
            df[df > 239] = 239
            df[df < 0] = 0
            coordinates = np.ravel_multi_index(df[:, :2].T, (240, 240))
            img = np.zeros(240 * 240)
            np.put(img, coordinates, df[:, 2])
            image = (img + image)
            df = np.array([p + i[0], t + i[1], s]).T.astype(int)
            df[df > 239] = 239
            df[df < 0] = 0
            coordinates = np.ravel_multi_index(df[:, :2].T, (240, 240))
            img = np.zeros(240 * 240)
            np.put(img, coordinates, df[:, 2])
            image = (img + image)

        return image

    def to_matrix(t, p, s):
        color = ((255) / (max_s) * s).round(0)
        price = ((239) / (max_p - min_p + 1e-14) * (p - min_p)).round(0)
        image = make_square(t, price, color, square_size)

        image = np.flip(image.reshape((240, 240)), axis=0)

        # price by volume
        price = price.clip(0, 239)
        df = np.array([price, t]).T.astype(int)
        coordinates = np.ravel_multi_index(df.T, (240, 240))
        temp_img = np.zeros(240 * 240)
        np.put(temp_img, coordinates, s)
        temp_img = np.flip(temp_img.reshape((240, 240)), axis=0)
        pbv = np.sum(temp_img, axis=1)
        return image, pbv

    img, pbv = to_matrix(idx, df["price"], df["size"])
    img = img.clip(0, 255)

    return img, pbv


def plot_orderbook(ord_backet_df, trd_backet_df, max_s, unit, time):
    df = pd.DataFrame(np.arange(time[0], time[1]), columns=['seconds'])
    ord_backet_df = ord_backet_df[ord_backet_df["seconds"].between(time[0], time[1])]
    df = pd.merge(df, ord_backet_df, on=['seconds'], how='left')
    # assume orderbook unchanged at empty seconds.
    df.fillna(method='ffill', inplace=True)
    # fill the starting second if missing
    df.fillna(method='bfill', inplace=True)
    idx = df['seconds'] - df.loc[0, 'seconds']
    trd_backet_df = trd_backet_df[trd_backet_df["seconds"].between(time[0], time[1])]
    # obtain y-axis range and remove points outside the range
    max_p = trd_backet_df.reset_index().loc[0, 'price'] + 120 * unit
    min_p = trd_backet_df.reset_index().loc[0, 'price'] - 120 * unit

    def to_matrix(t, p, s):
        color = ((255) / (max_s) * s).round(0)
        color[color >= 200] = 255
        color.loc[(s >= 100) & (s < 200)] = 150
        color.loc[(s > 0) & (s < 100)] = 100
        price = ((239) / (max_p - min_p + 1e-14) * (p - min_p)).round(0)
        df = np.array([price, t, color]).T.astype(int)
        coordinates = np.ravel_multi_index(df[:, :2].T, (240, 240))
        image = np.zeros(240 * 240)
        np.put(image, coordinates, df[:, 2])
        image = np.flip(image.reshape((240, 240)), axis=0)
        return image

    img = np.zeros((240, 240))
    for i in range(20):
        bp = df[f"bp{i + 1}"].clip(min_p, max_p)
        bs = df[f"bs{i + 1}"].clip(0, max_s)
        img += to_matrix(idx, bp, bs)
        ap = df[f"ap{i + 1}"].clip(min_p, max_p)
        asi = df[f"as{i + 1}"].clip(0, max_s)
        img += to_matrix(idx, ap, asi)

    return img

# ref: https://www.kaggle.com/code/mingyuhao/public-2nd-place-solution/edit
def calc_wap1(df: pd.DataFrame) -> pd.Series:
    wap = (df['bp1'] * df['as1'] + df['ap1'] * df['bs1']) / (df['bs1'] + df['as1']+1e-14)
    return wap

def calc_wap2(df: pd.DataFrame) -> pd.Series:
    wap = (df['bp2'] * df['as2'] + df['ap2'] * df['bs2']) / (df['bs2'] + df['as2']+1e-14)
    return wap

def realized_volatility(series):
    return np.sqrt(np.sum(series**2))

def log_return(series: np.ndarray):
    return np.log(series+1).diff()

def generate_aggregated(pbv, data, trade, time, date):
    df = pd.DataFrame(np.arange(time[0], time[1]), columns=['seconds'])

    # obtain bucket data
    trd_backet_df = data[data["seconds"].between(time[0], time[1])]

    df = pd.merge(df, trd_backet_df, on=['seconds'], how='left')
    # assume no trade at empty seconds.

    df['wap1'] = calc_wap1(df)
    df['wap2'] = calc_wap2(df)
    df['log_return1'] = log_return(df['wap1'])
    df['log_return2'] = log_return(df['wap2'])
    df['log_return_ask1'] = log_return(df['ap1'])
    df['log_return_ask2'] = log_return(df['ap2'])
    df['log_return_bid1'] = log_return(df['bp1'])
    df['log_return_bid2'] = log_return(df['bp2'])

    df['wap_balance'] = abs(df['wap1'] - df['wap2'])
    df['price_spread'] = (df['ap1'] - df['bp1']) / ((df['ap1'] + df['bp1']) / 2)
    df['bid_spread'] = df['bp1'] - df['bp2']
    df['ask_spread'] = df['ap1'] - df['ap2']
    df['total_volume'] = (df['as1'] + df['as2']) + (df['bs1'] + df['bs2'])
    df['volume_imbalance'] = abs((df['as1'] + df['as2']) - (df['bs1'] + df['bs2']))

    trade['log_return'] = log_return(trade['price'])

    features = {
        'wap1': [np.sum, np.mean, np.std],
        'wap2': [np.sum, np.mean, np.std],
        'log_return1': [np.sum, realized_volatility, np.mean, np.std],
        'log_return2': [np.sum, realized_volatility, np.mean, np.std],
        'log_return_ask1': [np.sum, realized_volatility, np.mean, np.std],
        'log_return_ask2': [np.sum, realized_volatility, np.mean, np.std],
        'log_return_bid1': [np.sum, realized_volatility, np.mean, np.std],
        'log_return_bid2': [np.sum, realized_volatility, np.mean, np.std],
        'wap_balance': [np.sum, np.mean, np.std],
        'price_spread': [np.sum, np.mean, np.std],
        'bid_spread': [np.sum, np.mean, np.std],
        'ask_spread': [np.sum, np.mean, np.std],
        'total_volume': [np.sum, np.mean, np.std],
        'volume_imbalance': [np.sum, np.mean, np.std]
    }

    features_trd = {
        'log_return': [realized_volatility],
        'size': [np.sum],
        'count': [np.mean],
    }

    agg = df.groupby(lambda _ : True).agg(features).reset_index(drop=True)
    aggtrd = trade.groupby(lambda _: True).agg(features_trd).reset_index(drop=True)

    t_diff = time[1] - time[0]
    for t in [time[0] + t_diff / 3 * 1, time[0] + t_diff / 3 * 2]:
        d = df[df['seconds'] >= t].groupby(lambda _ : True).agg(features).reset_index(drop=True)
        dtrd = trade[trade['seconds'] >= t].groupby(lambda _ : True).agg(features_trd).reset_index(drop=True)
        agg = np.append(agg, d)
        aggtrd = np.append(aggtrd, dtrd)
    all_agg = np.append(pbv, agg)
    all_agg = np.append(all_agg, aggtrd)
    # np.save(f'../input/pbv/{date}/{time[0]}~{time[1]}.npy', all_agg)
    return pd.concat([pd.Series([time[0]]), pd.Series(all_agg)]).reset_index(drop=True)



def make_image(data, trade, time, date, with_pbv=True):
    try:
        save_dir = f'../input/data/{date}/{time[0]}~{time[1]}.npy'
        # if os.path.exists(save_dir):
        #     in_dir = f"../input/pbv/agg_features_{date}.csv"
        #     all_features = pd.read_csv(in_dir)
        #     return all_features[all_features["time"] == time]
            # return np.load(save_dir), np.load(f'../input/pbv/{date}/{time[0]}~{time[1]}.npy', allow_pickle=True)
            # return

        uppers = trade['size'].quantile(0.99).max()
        unit=1
        R, pbv_s = plot_tradebook(trade, True, uppers, unit, time)
        G, pbv_b = plot_tradebook(trade, False, uppers, unit, time)
        B = plot_orderbook(data, trade, uppers, unit, time)
        img = np.uint8(np.stack([R, G, B], axis=-1))
        # plt.imshow(img)
        # plt.title(f'{time[0]}~{time[1]}', fontsize=30)
        # plt.savefig(f'../input/images/{date}/{time[0]}~{time[1]}.pdf')
        # plt.clf()
        # if with_pbv:
        agg = generate_aggregated(pbv_b + pbv_s, data, trade, time, date)
        np.save(save_dir, img)
        return agg

    except Exception as e:
        print(f"exception at {time}-{date}! {e}")

def generate_one_day_dataset(date, gap):
    print(f"generating dataset of date: {date}")
    os.makedirs(os.path.dirname(f'../input/data/{date}/'), exist_ok=True)
    os.makedirs(os.path.dirname(f'../input/images/{date}/'), exist_ok=True)
    os.makedirs(os.path.dirname(f'../input/pbv/'), exist_ok=True)
    os.makedirs(os.path.dirname(f'../input/targets/recur/'), exist_ok=True)
    # sum_img = np.zeros((240, 240, 3))
    ord_df = generate_ord_dataset(str(date))
    trd_df = generate_trd_dataset(str(date))
    vol_tradebook_recur(trd_df, date)
    vol_tradebook(trd_df, date)
    agg_dataframe = []
    i = 0
    c = 0
    while i < trd_df["seconds"].max() - 240:
        if i % 4320 == 0:
            print(f"...{i / 4320 * 5}%")
        agg = make_image(ord_df, trd_df, (i, i+240), date)
        agg_dataframe.append(agg)
        # sum_img  = sum_img + img
        i = i + gap
        c = c + 1
    all_agg = pd.DataFrame(agg_dataframe)
    all_agg.rename(columns={0: 'time'}, inplace=True)
    time_temp = all_agg["time"]
    all_agg = (all_agg - all_agg.mean()) / (all_agg.std()+1e-14)
    all_agg["time"] = time_temp
    all_agg.to_csv(f"../input/pbv/agg_features_{date}.csv", index=False)
    print(f"end generating dataset of date: {date}, {c} images generated")
    return c

def cal_std(i, count, sum_img, avg_img):
    return np.sqrt(np.sum(np.square(sum_img[:,:,i]/255-avg_img[i])/count*240*240))

def daterange(start_date, end_date):
    for n in range(int((end_date - start_date).days)):
        yield start_date + timedelta(n)

def generate_dataset(start_date, end_date):
    total_avg = np.zeros(3)
    total_std = np.zeros(3)
    gap = 10
    total_count = 0
    day_count = 0

    for single_date in daterange(start_date, end_date):
        date = single_date.strftime("%Y%m%d")
        count = generate_one_day_dataset(date, gap)
        print(f'total: {count}')
        total_count = total_count + count
        # avg_img = np.sum(np.sum(sum_img / 255, axis=0), axis=0) / (count * 240 * 240)
        # total_avg = total_avg + avg_img
        # total_std = total_std + np.array([cal_std(0, count, sum_img, avg_img),
        #                                   cal_std(1, count, sum_img, avg_img),
        #                                   cal_std(2, count, sum_img, avg_img)])
        day_count += 1
    return total_avg / day_count, total_std / day_count, total_count

def generate_dataset_parallel(start_date, end_date):
    # total_avg = np.zeros(3)
    # total_std = np.zeros(3)
    gap = 10
    # total_count = 0
    # day_count = 0
    def for_joblib(single_date):
        date = single_date.strftime("%Y%m%d")
        count = generate_one_day_dataset(date, gap)
        gc.collect()
        return True

    # Use parallel api to call parallel for loop
    df = Parallel(n_jobs=-1, verbose=1)(delayed(for_joblib)(single_date) for single_date in daterange(start_date, end_date))
    # Concatenate all the dataframes that return from Parallel
    return True

if __name__ == "__main__":
    start_date = dt(2021, 1, 8)
    end_date = dt(2021, 1, 9)
    generate_dataset(start_date, end_date)
    # start_date = dt(2021, 1, 12)
    # end_date = dt(2021, 1, 19)
    # generate_dataset_parallel(start_date, end_date)