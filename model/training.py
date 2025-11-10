import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

import os


def run_fedigl(clients, server, COMMUNICATION_ROUNDS, local_epoch, args, samp=None, frac=1.0):

    os.makedirs(f"my_outputs/{args.data_group}/seed{args.seed}", exist_ok=True)
    output_filename = f"my_outputs/{args.data_group}/seed{args.seed}/lambda3_{args.lambda3}_subgraph_ratio_{args.subgraph_ration}.txt"
    with open(output_filename, 'w') as f:
        f.write(f"start new round\n")
    
    for client in clients:
        client.download_from_server(server)

            
    for c_round in range(1, COMMUNICATION_ROUNDS + 1):
        if (c_round) % 10 == 0:
            print(f"  > round {c_round}")
            frame = pd.DataFrame()
            garph_nums = []
            acc_list = []
            for client in clients:
                loss, acc = client.evaluate()
                acc_list.append(acc)
                garph_nums.append(client.train_size)
            graph_nums_tensor = torch.tensor(garph_nums, dtype=torch.float32)
            acc_list_tensor = torch.tensor(acc_list, dtype=torch.float32)

            weighted_avg = torch.sum(graph_nums_tensor * acc_list_tensor) / torch.sum(graph_nums_tensor)
            
            ordinary_avg = torch.mean(acc_list_tensor)  

            print(f"Acc: {weighted_avg.item()}")
            os.makedirs(f"my_outputs/{args.data_group}/seed{args.seed}", exist_ok=True)

        selected_clients = clients

        for client in selected_clients:
            client.local_train(local_epoch)

        server.aggregate_weights(selected_clients)
        for client in selected_clients:
            client.download_from_server(server)

    frame = pd.DataFrame()
    for client in clients:
        loss, acc = client.evaluate()
        frame.loc[client.name, 'test_acc'] = acc

    def highlight_max(s):
        is_max = s == s.max()
        return ['background-color: yellow' if v else '' for v in is_max]

    fs = frame.style.apply(highlight_max).data
    print(fs)
    return frame


