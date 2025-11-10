import torch
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GCNConv, global_add_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree


class serverGIN(torch.nn.Module):
    def __init__(self, nlayer, nhid):
        super(serverGIN, self).__init__()
        self.graph_convs = torch.nn.ModuleList()
        self.nn1 = torch.nn.Sequential(torch.nn.Linear(nhid, nhid), torch.nn.ReLU(),
                                       torch.nn.Linear(nhid, nhid))
        self.graph_convs.append(WeightedGINConv(self.nn1))
        for l in range(nlayer - 1):
            self.nnk = torch.nn.Sequential(torch.nn.Linear(nhid, nhid), torch.nn.ReLU(),
                                           torch.nn.Linear(nhid, nhid))
            self.graph_convs.append(WeightedGINConv(self.nnk))

        self.inv_generator = torch.nn.Sequential(torch.nn.Linear(nhid, nhid))
        self.graph_convs3 = torch.nn.ModuleList()
        self.nn1_3 = torch.nn.Sequential(torch.nn.Linear(
            nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
        self.graph_convs3.append(WeightedGINConv(self.nn1_3))
        for l in range(nlayer - 1):
            self.nnk_3 = torch.nn.Sequential(torch.nn.Linear(
                nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
            self.graph_convs3.append(WeightedGINConv(self.nnk_3))


class WeightedGINConv(MessagePassing):
    def __init__(self, nn, eps=0, train_eps=False, **kwargs):
        super(WeightedGINConv, self).__init__(aggr='add', **kwargs)
        self.nn = nn
        self.initial_eps = eps
        if train_eps:
            self.eps = torch.nn.Parameter(torch.Tensor([eps]))
        else:
            self.register_buffer('eps', torch.Tensor([eps]))

    def forward(self, x, edge_index, edge_weight=None):
        if edge_weight is None:
            edge_weight = torch.ones(
                (edge_index.size(1),), dtype=x.dtype, device=x.device)

        edge_index, edge_weight = add_self_loops(edge_index, edge_attr=edge_weight,
                                                 fill_value=1, num_nodes=x.size(self.node_dim))

        x = x.unsqueeze(-1) if x.dim() == 1 else x
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        out += (1 + self.eps) * x
        return self.nn(out)

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j

    def update(self, aggr_out):
        return aggr_out


class GIN(torch.nn.Module):
    def __init__(self, nfeat, nhid, nclass, nlayer, dropout, args):
        super(GIN, self).__init__()
        self.num_layers = nlayer
        self.dropout = dropout

        self.pre = torch.nn.Sequential(torch.nn.Linear(nfeat, nhid))

        self.inv_generator = torch.nn.Sequential(torch.nn.Linear(nhid, nhid))

        self.graph_convs = torch.nn.ModuleList()
        self.nn1 = torch.nn.Sequential(torch.nn.Linear(
            nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
        self.graph_convs.append(WeightedGINConv(self.nn1))
        for l in range(nlayer - 1):
            self.nnk = torch.nn.Sequential(torch.nn.Linear(
                nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
            self.graph_convs.append(WeightedGINConv(self.nnk))

        self.graph_convs2 = torch.nn.ModuleList()
        self.nn1_2 = torch.nn.Sequential(torch.nn.Linear(
            nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
        self.graph_convs2.append(WeightedGINConv(self.nn1_2))
        for l in range(nlayer - 1):
            self.nnk_2 = torch.nn.Sequential(torch.nn.Linear(
                nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
            self.graph_convs2.append(WeightedGINConv(self.nnk_2))

        self.graph_convs3 = torch.nn.ModuleList()
        self.nn1_3 = torch.nn.Sequential(torch.nn.Linear(
            nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
        self.graph_convs3.append(WeightedGINConv(self.nn1_3))
        for l in range(nlayer - 1):
            self.nnk_3 = torch.nn.Sequential(torch.nn.Linear(
                nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
            self.graph_convs3.append(WeightedGINConv(self.nnk_3))

        self.graph_convs4 = torch.nn.ModuleList()
        self.nn1_4 = torch.nn.Sequential(torch.nn.Linear(
            nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
        self.graph_convs4.append(WeightedGINConv(self.nn1_4))
        for l in range(nlayer - 1):
            self.nnk_4 = torch.nn.Sequential(torch.nn.Linear(
                nhid, nhid), torch.nn.ReLU(), torch.nn.Linear(nhid, nhid))
            self.graph_convs4.append(WeightedGINConv(self.nnk_4))

        self.post = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid), torch.nn.ReLU())
        self.readout = torch.nn.Sequential(torch.nn.Linear(nhid, nclass))

        self.prev_grad_1 = None
        self.prev_grad_2 = None

        self.lambda1 = args.lambda1
        self.lambda2 = args.lambda1
        self.lambda3 = args.lambda1
        self.subgraph_ration = args.subgraph_ration

    def forward_global(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.pre(x)

        for i in range(len(self.graph_convs)):
            inv_x = self.graph_convs3[i](x, edge_index)
            inv_x = F.relu(inv_x)
            inv_x = F.dropout(inv_x, self.dropout, training=self.training)

        m = inv_x @ inv_x.T
        row, col = edge_index
        edge_weight = m[row, col]

        num_edges = edge_weight.size(0)
        num_top_edges = int(self.subgraph_ration * num_edges)
        edge_weight = edge_weight.softmax(0)
        top_edge_indices = torch.topk(edge_weight, num_top_edges)[1]


        top_mask = torch.zeros(
            num_edges, dtype=torch.bool, device=edge_index.device)
        top_mask[top_edge_indices] = True
        remaining_mask = ~top_mask

        top_row = row[top_mask]
        top_col = col[top_mask]
        top_edge_index = torch.stack((top_row, top_col), dim=0)
        top_edge_weight = edge_weight[top_mask]

        remaining_row = row[remaining_mask]
        remaining_col = col[remaining_mask]
        remaining_edge_index = torch.stack(
            (remaining_row, remaining_col), dim=0)
        remaining_edge_weight = edge_weight[remaining_mask]

        for i in range(len(self.graph_convs)):
            x1 = self.graph_convs[i](x, top_edge_index, top_edge_weight)
            x1 = F.relu(x1)
            x1 = F.dropout(x1, self.dropout, training=self.training)

        for i in range(len(self.graph_convs)):
            x2 = self.graph_convs4[i](
                x, remaining_edge_index, remaining_edge_weight)
            x2 = F.relu(x2)
            x2 = F.dropout(x2, self.dropout, training=self.training)

        x5 = global_add_pool(x1 + x2, batch)
        x5 = self.post(x5)
        x5 = F.dropout(x5, self.dropout, training=self.training)
        x5 = self.readout(x5)
        x5 = F.log_softmax(x5, dim=1)

        return x5, x, x1, remaining_edge_index, remaining_edge_weight, batch

    def forward_client(self, x, x1, remaining_edge_index, remaining_edge_weight, batch):

        for i in range(len(self.graph_convs)):
            x3 = self.graph_convs2[i](
                x.detach(), remaining_edge_index.detach())
            x3 = F.relu(x3)
            x3 = F.dropout(x3, self.dropout, training=self.training)

        x4 = global_add_pool(x1 + x3, batch)
        x4 = self.post(x4)
        x4 = F.dropout(x4, self.dropout, training=self.training)
        x4 = self.readout(x4)
        x4 = F.log_softmax(x4, dim=1)

        return x4

    def loss(self, pred, label):
        return F.nll_loss(pred, label)

    def backward(self, loss):


        reg_loss = torch.tensor(0.0, requires_grad=True).to(loss.device)


        x1_grads = []
        x2_grads = []


        for param in self.graph_convs.parameters():
            if param.grad is not None:
                x1_grads.append(param.grad.clone())


        for param in self.graph_convs4.parameters():
            if param.grad is not None:
                x2_grads.append(param.grad.clone())


        if self.prev_grad_1 is not None and len(x1_grads) > 0:
 
            x1_grad_diff = [torch.norm(grad - prev_grad, p=2)
                            for grad, prev_grad in zip(x1_grads, self.prev_grad_1)]
            x1_grad_diff_sum = sum(x1_grad_diff)
            reg_loss += self.lambda1 * x1_grad_diff_sum  


            x2_grad_diff = [torch.norm(grad - prev_grad, p=2)
                            for grad, prev_grad in zip(x2_grads, self.prev_grad_2)]
            x2_grad_diff_sum = sum(x2_grad_diff)
            reg_loss -= self.lambda2 * x2_grad_diff_sum  

            loss = loss + self.lambda3*reg_loss


        loss.backward(retain_graph=True)
