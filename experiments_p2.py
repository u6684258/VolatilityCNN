from Trainer_new_lstm import run_script as run_script_rnn
from Trainer_new_no_kfold import run_script as run_script_agg
from generate_dataset import generate_dataset, generate_dataset_parallel
from datetime import date
import sys

if __name__ == "__main__":

    device = sys.argv[1]
    print(f"experiment script using device {device}")

    experiment_list = [
        date(2021, 1, 20),
        date(2021, 1, 21),
        date(2021, 1, 22),
        date(2021, 1, 23),
        date(2021, 1, 24),
        date(2021, 1, 25),
        date(2021, 1, 26),
        date(2021, 1, 27),
        date(2021, 1, 28),
        date(2021, 1, 29),
        date(2021, 1, 30),
        date(2021, 1, 31),
        # date(2021, 10, 30),
        # date(2021, 10, 31),
    ]
    for i in range(len(experiment_list)-1):
        start_date = experiment_list[i]
        end_date = experiment_list[i+1]
        # generate_dataset(start_date, end_date)
        # generate_dataset_parallel(start_date, end_date)
        run_script_agg(start_date, end_date, device_code=device)
        run_script_rnn(start_date, end_date, device_code=device)


