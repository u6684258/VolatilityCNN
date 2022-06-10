from Trainer_new_lstm import run_script as run_script_rnn
from Trainer_new_no_kfold import run_script as run_script_agg
from generate_dataset import generate_dataset, generate_dataset_parallel
from datetime import date
import sys

if __name__ == "__main__":

    device = sys.argv[1]
    print(f"experiment script using device {device}")
    print(type(device))

    experiment_list = [
        date(2021, 1, 1),
        date(2021, 1, 2),
        date(2021, 1, 3),
        date(2021, 1, 4),
        date(2021, 1, 5),
        date(2021, 1, 6),
        date(2021, 1, 7),
        date(2021, 1, 8),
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


