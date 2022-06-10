import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import generate_dataset
import Trainer_new_no_kfold
import matplotlib.pyplot as plt
import os


def calc_volatility(trd_df, time):
    use_df = trd_df[trd_df["seconds"] >= time[0]]
    use_df = use_df[use_df["seconds"] < time[1]]["price"]
    return np.sqrt(np.sum((np.log(use_df + 1).diff()) ** 2)) * 1e3


def generate_one_bucket(date, time, ord_df=None, trd_df=None):
    if ord_df is None:
        ord_df = generate_dataset.generate_ord_dataset(str(date))
    if trd_df is None:
        trd_df = generate_dataset.generate_trd_dataset(str(date))
    img, agg = make_image(ord_df, trd_df, time, str(date))

    return img, agg


def make_image(data, trade, time, date, with_pbv=True):
    try:
        save_dir = f'../input/data/{date}/{time[0]}~{time[1]}.npy'
        if os.path.exists(save_dir):
            in_dir = f"../input/pbv/agg_features_{date}.csv"
            all_features = pd.read_csv(in_dir)
            return np.load(save_dir), all_features[all_features["time"] == time[0]]

        uppers = trade['size'].quantile(0.99).max()
        unit = 1
        R, pbv_s = generate_dataset.plot_tradebook(trade, True, uppers, unit, time)
        G, pbv_b = generate_dataset.plot_tradebook(trade, False, uppers, unit, time)
        B = generate_dataset.plot_orderbook(data, trade, uppers, unit, time)
        img = np.uint8(np.stack([R, G, B], axis=-1))
        agg = generate_dataset.generate_aggregated(pbv_b + pbv_s, data, trade, time, date)
        return img, agg

    except Exception as e:
        print(f"exception at {time}-{date}! {e}")


def prediction(model, date, time, model_name, ord_df=None, trd_df=None):
    img, agg = generate_one_bucket(date, time, ord_df, trd_df)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.0048207, 0.00484838, 0.00234422], std=[0.11852977, 0.1181781, 0.0595589]),
    ])
    sample_img = transform(Image.fromarray(img))
    sample_img = (sample_img).unsqueeze(0)
    sample_agg = torch.reshape(torch.as_tensor(agg.loc[:, agg.columns != 'time'].to_numpy()).float(), (-1,)).unsqueeze(
        0)

    with torch.no_grad():
        if model_name == "custom_aggregate_1" or model_name == "custom_aggregate_2":
            output = model(sample_img, sample_agg)
        else:
            output = model(sample_img)

    return output


def load_model(model_name, date):
    model_param = {
        'optimiser': 'adam',
        'img_shape': 240,
        'n_features': 393
    }
    if model_name == "custom_aggregate_1":
        model = Trainer_new_no_kfold.AggreModelType1(model_param)
        model.load_state_dict(torch.load(f"custom_aggregate_1_{date[:4]}-{date[4:6]}-{date[6:8]}.pt", map_location='cpu'))
    else:
        model = Trainer_new_no_kfold.AggreModelType1(model_param)
        model.load_state_dict(torch.load(f"custom_aggregate_1_{date[:4]}-{date[4:6]}-{date[6:8]}.pt", map_location='cpu'))

    model.eval()

    return model


class Market():
    def __init__(self, trd_df):
        self.trd_df = trd_df
        self.long_positions = {}
        self.long_idx = 0
        self.short_positions = {}
        self.short_idx = 0
        self.cost = 0

    def open_long(self, money, seconds):
        cur_price = self.trd_df[self.trd_df["seconds"] == seconds]["price"].values[0]
        self.long_positions[self.long_idx] = (money / cur_price, cur_price)
        self.long_idx += 1
        return self.long_idx - 1

    def close_long(self, idx, seconds):
        cur_price = self.trd_df[self.trd_df["seconds"] == seconds]["price"].values[0]
        order_vol, order_price = self.long_positions[idx]
        profit = (cur_price - order_price) * order_vol
        self.long_positions[idx] = None
        return profit

    def open_short(self, amount, seconds):
        cur_price = self.trd_df[self.trd_df["seconds"] == seconds]["price"].values[0]
        ## 10X leverage
        self.short_positions[self.short_idx] = (amount, cur_price)
        self.short_idx += 1
        return self.short_idx - 1

    def close_short(self, idx, seconds):
        cur_price = self.trd_df[self.trd_df["seconds"] == seconds]["price"].values[0]
        order_vol, order_price = self.short_positions[idx]
        profit = -(cur_price - order_price) * order_vol
        cost = order_vol * cur_price * 0.01
        self.cost += cost
        self.short_positions[idx] = None
        return profit - cost

    def calc_profit(self, second):
        profit = 0
        cur_price = self.trd_df[self.trd_df["seconds"] == second]["price"].values[0]
        for idx, order in self.short_positions.items():
            if order is not None:
                order_amount, order_price = order
                profit += order_amount * (order_price - cur_price)
                profit -= order_amount * cur_price * 0.001
        for idx, order in self.long_positions.items():
            if order is not None:
                order_amount, order_price = order
                profit += order_amount * (cur_price - order_price)
        return profit - self.cost

    def print_portfolio(self, second):

        return f"""long pos:
  {self.long_positions}
short pos:
  {self.short_positions}
profit:
  {self.calc_profit(second)}\n"""


def get_price(trd_df, second):
    return trd_df[trd_df["seconds"] == second]["price"].values[0]


def hedge_simulation_bolinger(bucket_range, which_vol, scale, init_value=10000, patience = 2, show_pic = False):
    up_lines = []
    low_lines = []
    up_lines2 = []
    low_lines2 = []
    price_lines = []

    for minute in tqdm(range(bucket_range[0], bucket_range[1]), total=bucket_range[1] - bucket_range[0], desc="generate bands"):
        cur_second = minute * 60
        train_start_time = cur_second - 240
        predict_end_time = cur_second + 60


        mAp = trd_df[trd_df["seconds"].between(cur_second-60, predict_end_time, inclusive="left")]["price"].rolling(60).mean().iloc[-60:]
        # volatility predictions
        # check whether open new hedge
        if which_vol == "r" or which_vol == "n":
            vol = (volatilities[volatilities["minute"] == minute]["volatility"]).values[0] / 1e3
        elif which_vol == "p":
            vol = prediction(model, date, (train_start_time, cur_second), model_name, ord_df, trd_df).numpy()[0][0] / 1e3
        elif which_vol == "h":
            #             vol = calc_volatility(ground_truth, (cur_second-60, cur_second)).round(4)
            vol = (volatilities[volatilities["minute"] == minute - 1]["volatility"]).values[0] / 1e3
        else:
            # vol = (volatilities[volatilities["minute"] == minute]["volatility"]).values[0] / 1e3
            vol = np.std(trd_df[trd_df["seconds"].between(train_start_time, cur_second, inclusive="left")]["price"])/mAp.iloc[0]

        # get bolinger band:
        upper_bound = mAp + vol * mAp
        lower_bound = mAp - vol * mAp
        # upper_bound2 = mAp + vol * mAp * 2
        # lower_bound2 = mAp - vol * mAp * 2


        up_lines.append(upper_bound)
        low_lines.append(lower_bound)
        # up_lines2.append(upper_bound2)
        # low_lines2.append(lower_bound2)
        # up_line = np.full(60, upper_bound)
        # low_line = np.full(60, lower_bound)
        # up_lines.append(up_line)
        # low_lines.append(low_line)
        # up_line2 = np.full(60, upper_bound2)
        # low_line2 = np.full(60, lower_bound2)
        # up_lines2.append(up_line2)
        # low_lines2.append(low_line2)
        price_lines.append(
            (trd_df[trd_df["seconds"].between(cur_second, predict_end_time, inclusive="left")]["price"]).to_numpy())

    up_lines = np.hstack(up_lines)
    low_lines = np.hstack(low_lines)
    # up_lines2 = np.hstack(up_lines2)
    # low_lines2 = np.hstack(low_lines2)
    price_lines = np.hstack(price_lines)

    x_axis = np.arange(bucket_range[0] * 60, bucket_range[1] * 60)

    if show_pic:
        fig = plt.figure(figsize=(10, 5))
        plt.plot(x_axis, price_lines, "-k", label="price", linewidth=0.5, alpha=0.5)
        plt.plot(x_axis, up_lines, label="up", linewidth=0.5)
        plt.plot(x_axis, low_lines, label="low", linewidth=0.5)
    # plt.plot(x_axis, up_lines2, label="up2")
    # plt.plot(x_axis, low_lines2, label="low2")
    # plt.legend()
    # plt.show()

    # simulation
    strategy_matrix = pd.DataFrame(np.array([x_axis, up_lines, price_lines, low_lines]).T,
                                   columns=['x_axis', 'up_lines', 'price_lines', 'low_lines'])
    orderbook_snap = ord_df[
        ord_df["seconds"].between(bucket_range[0] * 60, bucket_range[1] * 60 + 60, inclusive="left")].reset_index(
        drop=True)
    long_position = []
    short_position = []
    profit_line = []
    long_band = None
    short_band = None
    main = None
    hedged = False
    cur_patience = patience
    change_pos = False
    patience_reason = False
    profit = 0
    cost = 0.0000
    for idx, row in tqdm(strategy_matrix.iterrows(), total=strategy_matrix.shape[0], desc="simulating"):
        # check_long_condition
        cur_price = row["price_lines"]
        cur_orderbook = orderbook_snap.iloc[idx, :]
        tolerance = max((row["up_lines"] - row["low_lines"]) / 2  * scale, 1)

        ## no current position
        if len(long_position) == 0 and len(short_position) == 0:
            ## current price is above upper band one:
            if abs(cur_price - row["up_lines"]) < tolerance:
                ## open short position, save current band
                volume = max(init_value / cur_price, 0)
                short_position.append((cur_orderbook["bp1"], volume))
                short_band = row
                main = "s"
                cur_patience = patience
                patience_reason = False
                hedged = False
                if show_pic:
                    plt.plot(idx+bucket_range[0] * 60, cur_orderbook["bp1"], "ro", ms=3)
                    print(f"{idx}: new short {volume}, {cur_orderbook['bp1']}, {cur_price}")

            elif abs(row["low_lines"] - cur_price) < tolerance:
                volume = max(init_value / cur_price, 0)
                long_position.append((cur_orderbook["ap1"], volume))
                long_band = row
                main = "l"
                cur_patience = patience
                patience_reason = False
                hedged = False
                if show_pic:
                    plt.plot(idx+bucket_range[0] * 60, cur_orderbook["ap1"], "go", ms=3)
                    print(f"{idx}: new long {volume}, {cur_orderbook['ap1']}, {cur_price}")

        ## there is an opened position, no hedge
        elif len(long_position) == 0:
            close_short = False
            open_long = False
            ## price reaches second upper band
            if cur_price - row["up_lines"] > 2 * tolerance and which_vol != "n":
                open_long = True
                close_short = True
            ## price reaches opposite band, close current position for profit
            elif (cur_price - row["low_lines"]) < 2 * tolerance and not hedged:
                close_short = True
            elif (row["up_lines"] + row["low_lines"])/2 - cur_price < tolerance and hedged:
                close_short = True
                hedged = False
            elif row["up_lines"] > short_band["up_lines"]:
                cur_patience -= 1
            if cur_patience <= 0 or row["up_lines"] - short_band["up_lines"] > 10 * tolerance and which_vol != "n":
                ## market is moving against me, hedge short position with a long position
                open_long = True
                close_short = True
                patience_reason = True
            if open_long:
                ## high risk, hedge short position with a long position
                volume = short_position[0][1]
                long_position.append((cur_orderbook["ap1"], volume))
                hedged = not patience_reason
                long_band = row
                cur_patience = patience
                patience_reason = False
                if show_pic:
                    plt.plot(idx+bucket_range[0] * 60, cur_orderbook["ap1"], "go", ms=3)
                    print(f"{idx}: new hedge long {volume}, {cur_orderbook['ap1']}, {cur_price} reason: {patience_reason}")
            if close_short:
                profit += short_position[0][1] * (short_position[0][0] - cur_orderbook["ap1"]) - \
                          short_position[0][1] * cur_price * cost
                short_position.pop()
                main = None
                short_band = None
                cur_patience = patience
                patience_reason = False
                if show_pic:
                    plt.plot(idx + bucket_range[0] * 60, cur_orderbook["ap1"], "go", ms=3)
                    print(f"{idx}: close short {profit}, {cur_orderbook['ap1']}, {cur_price}")


        elif len(short_position) == 0:
            close_long = False
            open_short = False
            ## price reaches second lower band
            if row["low_lines"] - cur_price > 2 * tolerance and which_vol != "n":
                close_long = True
                open_short = True

            ## price reaches opposite band, close current position for profit
            elif (row["up_lines"] - cur_price) < 2 * tolerance and not hedged:
                close_long = True
            elif cur_price - (row["up_lines"] + row["low_lines"])/2 < tolerance and hedged:
                close_long = True
                hedged = False

            elif row["low_lines"] < long_band["low_lines"]:
                cur_patience -= 1
            if cur_patience <= 0 or long_band["low_lines"] - row["low_lines"] > 10 * tolerance and which_vol != "n":
                ## market is moving against me, hedge long position with a short position
                open_short = True
                close_long = True
                patience_reason = True
            if open_short:
                ## high risk, hedge long position with a short position
                volume = long_position[0][1]
                short_position.append((cur_orderbook["bp1"], volume))
                hedged = not patience_reason
                short_band = row
                cur_patience = patience
                patience_reason = False
                if show_pic:
                    plt.plot(idx + bucket_range[0] * 60, cur_orderbook["bp1"], "ro", ms=3)
                    print(f"{idx}: new hedge short {volume}, {cur_orderbook['bp1']}, {cur_price} reason: {patience_reason}")
            if close_long:
                profit = long_position[0][1] * (cur_orderbook["bp1"] - long_position[0][0]) - \
                            long_position[0][1] * cur_price * cost
                long_position.pop()
                main = None
                long_band = None
                cur_patience = patience
                patience_reason = False
                if show_pic:
                    plt.plot(idx+bucket_range[0] * 60, cur_orderbook["bp1"], "ro", ms=3)
                    print(f"{idx}: close long {profit}, {cur_orderbook['bp1']}, {cur_price}")


        # there is a hedge. Check current band states
        # else:
        #     if abs(cur_price - row["up_lines"] - tolerance) < 1:
        #         result_profit = long_position[0][1] * (cur_orderbook["bp1"] - long_position[0][0]) - \
        #                     long_position[0][1] * cur_price * cost
        #         profit += result_profit
        #         long_position.pop()
        #         long_band = None
        #         hedged = False
        #         if main == "l":
        #             main = "s"
        #         else:
        #             short_band += result_profit
        #         plt.plot(idx+bucket_range[0] * 60, cur_orderbook["bp1"], "ro", ms=3)
        #         print(f"{idx}: close long {profit}, {cur_orderbook['bp1']}, {cur_price}")
        #
        #     elif abs(row["low_lines"]+tolerance - cur_price) < 1:
        #         result_profit = short_position[0][1] * (short_position[0][0] - cur_orderbook["ap1"]) - \
        #                     short_position[0][1] * cur_price * cost
        #         profit += result_profit
        #         short_position.pop()
        #         short_band = None
        #         hedged = False
        #         if main == "s":
        #             main = "l"
        #         else:
        #             long_band -= result_profit
        #         plt.plot(idx+bucket_range[0] * 60, cur_orderbook["ap1"], "go", ms=3)
        #         print(f"{idx}: close short {profit}, {cur_orderbook['ap1']}, {cur_price}")

        if int(str(idx)) % 3600 == 0:
            current_profit = profit
            if len(long_position) > 0:
                current_profit += long_position[0][1] * (cur_price - long_position[0][0]) - \
                                long_position[0][1] * cur_price * cost
            if len(short_position) > 0:
                current_profit += short_position[0][1] * (short_position[0][0] - cur_price) - \
                             short_position[0][1] * cur_price * cost
            profit_line.append(current_profit)


    if len(short_position) > 0:
        profit += short_position[0][1] * (short_position[0][0] - orderbook_snap.iloc[-1]["ap1"])
    if len(long_position) > 0:
        profit += long_position[0][1] * (orderbook_snap.iloc[-1]["bp1"] - long_position[0][0])

    if show_pic:
        plt.show()
    return profit_line, profit


if __name__ == "__main__":
    date = 20210109
    for date in range(20210109, 20210115):
        print(f"simulating date {date}")
        model_name = "custom_aggregate_1"
        model = load_model(model_name, str(date-1))
        ord_df = generate_dataset.generate_ord_dataset(str(date))
        trd_df = generate_dataset.generate_trd_dataset(str(date))

        volatilities = pd.read_csv(f"../input/targets/recur/vol_tradebook-{date}.csv")

        i = 60
        d = 1200
        profit_r_list = []
        profit_p_list = []
        profit_h_list = []
        profit_n_list = []
        init_profit = 10000
        scale = 0.1
        patience = 90
        show_pic = False

        for i in tqdm(range(60, 1260, 1200), desc='>---- progress: '):
            line_r, profit_r = hedge_simulation_bolinger((i, (i + d)), "r", scale, init_profit, patience, show_pic)
            line_p, profit_p = hedge_simulation_bolinger((i, (i + d)), "p", scale, init_profit,patience, show_pic)
            line_h, profit_h = hedge_simulation_bolinger((i, (i + d)), "h", scale, init_profit, patience, show_pic)
            line_n, profit_n = hedge_simulation_bolinger((i, (i + d)), "k", scale, init_profit, patience, show_pic)
            profit_r_list.append(profit_r)
            profit_p_list.append(profit_p)
            profit_h_list.append(profit_h)
            profit_n_list.append(profit_n)
        df = pd.DataFrame(data={"real": profit_r_list, "predict": profit_p_list, "historical": profit_h_list, "none": profit_n_list})
        # df = pd.read_csv(f"simulations_all-{date}-v2.1.csv")
        # df["none"] = profit_n_list
        # df = pd.DataFrame(data={"real": line_r, "predict": line_p, "historical": line_h, "none": line_n})
        df.to_csv(f"simulations_all-{date}-v2.2.csv")
        # print(line_r)
        #     print(profit_r)
            # print(profit_p)
            # print(profit_h)
            # print(profit_n)



