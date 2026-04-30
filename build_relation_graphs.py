from functools import reduce
from torch_scatter import scatter_add
from torch_geometric.data import Data
import torch
import torch_geometric.utils.degree as degree

# ----- ULTRA relation graph (h2h, t2t, h2t, t2h) ----- #

def build_ultra_relation_graph(graph):

    # expect the graph is already with inverse edges

    edge_index, edge_type = graph.edge_index, graph.edge_type
    num_nodes, num_rels = graph.num_nodes, graph.num_relations
    device = edge_index.device

    Eh = torch.vstack([edge_index[0], edge_type]).T.unique(dim=0)  # (num_edges, 2)
    Dh = scatter_add(torch.ones_like(Eh[:, 1]), Eh[:, 0])

    EhT = torch.sparse_coo_tensor(
        torch.flip(Eh, dims=[1]).T, 
        torch.ones(Eh.shape[0], device=device) / Dh[Eh[:, 0]], 
        (num_rels, num_nodes)
    )
    Eh = torch.sparse_coo_tensor(
        Eh.T, 
        torch.ones(Eh.shape[0], device=device), 
        (num_nodes, num_rels)
    )
    Et = torch.vstack([edge_index[1], edge_type]).T.unique(dim=0)  # (num_edges, 2)

    Dt = scatter_add(torch.ones_like(Et[:, 1]), Et[:, 0])
    assert not (Dt[Et[:, 0]] == 0).any()

    EtT = torch.sparse_coo_tensor(
        torch.flip(Et, dims=[1]).T, 
        torch.ones(Et.shape[0], device=device) / Dt[Et[:, 0]], 
        (num_rels, num_nodes)
    )
    Et = torch.sparse_coo_tensor(
        Et.T, 
        torch.ones(Et.shape[0], device=device), 
        (num_nodes, num_rels)
    )

    Ahh = torch.sparse.mm(EhT, Eh).coalesce()
    Att = torch.sparse.mm(EtT, Et).coalesce()
    Aht = torch.sparse.mm(EhT, Et).coalesce()
    Ath = torch.sparse.mm(EtT, Eh).coalesce()

    hh_edges = torch.cat([Ahh.indices().T, torch.zeros(Ahh.indices().T.shape[0], 1, dtype=torch.long).fill_(0)], dim=1)  # head to head
    tt_edges = torch.cat([Att.indices().T, torch.zeros(Att.indices().T.shape[0], 1, dtype=torch.long).fill_(1)], dim=1)  # tail to tail
    ht_edges = torch.cat([Aht.indices().T, torch.zeros(Aht.indices().T.shape[0], 1, dtype=torch.long).fill_(2)], dim=1)  # head to tail
    th_edges = torch.cat([Ath.indices().T, torch.zeros(Ath.indices().T.shape[0], 1, dtype=torch.long).fill_(3)], dim=1)  # tail to head
    
    rel_graph = Data(
        edge_index=torch.cat([hh_edges[:, [0, 1]].T, tt_edges[:, [0, 1]].T, ht_edges[:, [0, 1]].T, th_edges[:, [0, 1]].T], dim=1), 
        edge_type=torch.cat([hh_edges[:, 2], tt_edges[:, 2], ht_edges[:, 2], th_edges[:, 2]], dim=0),
        num_nodes=num_rels, 
        num_relations=4
    )

    graph.relation_graph = rel_graph
    return graph


# ----- MOTIF relation hypergraph (h2h, t2t, h2t, t2h + k-ary motifs) ----- #

def spreshape_back_32(sp):
    """
    Reshape a sparse tensor with signature (i,j,k) -> (i, j*k)
    """
    i, j, k = sp.indices()[0], sp.indices()[1], sp.indices()[2]
    val = sp.values()
    jk = j * sp.size(2) + k
    reshaped_indices = torch.stack((i, jk))
    return torch.sparse_coo_tensor(reshaped_indices, val, (sp.size(0), sp.size(1) * sp.size(2))).coalesce()

def spreshape_back_23(sp, k):
    """
    Reshape a sparse tensor with signature (i,j*k) -> (i, j, k)
    """
    input_k = k
    i, jk = sp.indices()[0], sp.indices()[1]
    val = sp.values()
    j = jk // k
    k = jk % k
    reshaped_indices = torch.stack((i, j, k))
    return torch.sparse_coo_tensor(reshaped_indices, val, (sp.size(0), sp.size(1) // input_k, input_k)).coalesce()

def spreshape_front_32(sp):
    """
    Reshape a sparse tensor with signature (i,j,k) -> (i*j,k)
    """
    i, j, k = sp.indices()[0], sp.indices()[1], sp.indices()[2]
    val = sp.values()
    ij = i * sp.size(1) + j
    reshaped_indices = torch.stack((ij, k))
    return torch.sparse_coo_tensor(reshaped_indices, val, (sp.size(0)*sp.size(1), sp.size(2))).coalesce()

def spreshape_front_23(sp, j):
    """
    Reshape a sparse tensor with signature (i*j,k) -> (i, j, k)
    """
    input_j = j
    ij, k = sp.indices()[0], sp.indices()[1]
    val = sp.values()
    i = ij // j
    j = ij % j
    reshaped_indices = torch.stack((i, j, k))
    return torch.sparse_coo_tensor(reshaped_indices, val, (sp.size(0) // input_j, input_j, sp.size(1))).coalesce()

def build_motif_relation_hypergraph(graph, max_arity=3):
    

    edge_index, edge_type = graph.edge_index, graph.edge_type
    num_nodes, num_rels = graph.num_nodes, graph.num_relations
    device = graph.device
    num_rels = torch.tensor(num_rels, device=device) if type(num_rels) is int else num_rels.clone().detach().to(device)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    Eh = torch.vstack([edge_index[0], edge_type]).T.unique(dim=0)  # (num_edges, 2)

    EhT = torch.sparse_coo_tensor(
        torch.flip(Eh, dims=[1]).T, 
        torch.ones(Eh.shape[0], device=device), 

        (num_rels, num_nodes)
    )
    Eh = torch.sparse_coo_tensor(
        Eh.T, 
        torch.ones(Eh.shape[0], device=device), 
        (num_nodes, num_rels)
    )
    Et = torch.vstack([edge_index[1], edge_type]).T.unique(dim=0)  # (num_edges, 2)
    Dt = scatter_add(torch.ones_like(Et[:, 1]), Et[:, 0])
    assert not (Dt[Et[:, 0]] == 0).any()

    EtT = torch.sparse_coo_tensor(
        torch.flip(Et, dims=[1]).T, 
        torch.ones(Et.shape[0], device=device),

        (num_rels, num_nodes)
    )
    Et = torch.sparse_coo_tensor(
        Et.T, 
        torch.ones(Et.shape[0], device=device), 
        (num_nodes, num_rels)
    )

    
    forward_adj = torch.vstack([edge_index[0],edge_type,edge_index[1]]).to(device) # E x R x E
    
    
    forward_adj = torch.sparse_coo_tensor(forward_adj, 
              torch.ones(forward_adj.shape[1], device = device), 
              (num_nodes,num_rels,num_nodes))
    forward_adj = forward_adj.coalesce()
    
    temp_tf = spreshape_front_32(
                spreshape_back_23(
                    torch.sparse.mm(
                        EtT,
                        spreshape_back_32(forward_adj)
                    ),
                    num_nodes
                ))
    
    temp_hf  = spreshape_front_32(
                spreshape_back_23(
                    torch.sparse.mm(
                        EhT,
                        spreshape_back_32(forward_adj)
                    ),
                   num_nodes
                )
            )


    # Implement all 3-length path
    num_rels = torch.tensor(num_rels, device=device) if type(num_rels) is int else num_rels.clone().detach().to(device)

    Atfh = spreshape_front_23(torch.sparse.mm(temp_tf,Eh),num_rels)
    Atft = spreshape_front_23(torch.sparse.mm(temp_tf,Et),num_rels)
    Ahft = spreshape_front_23(torch.sparse.mm(temp_hf,Et),num_rels)
    Ahfh = spreshape_front_23(torch.sparse.mm(temp_hf,Eh),num_rels)


    tfh_edges = torch.cat([Atfh.indices().T, torch.zeros(Atfh.indices().T.shape[0], 1, dtype=torch.long).fill_(3).to(device)], dim=1)  
    tft_edges = torch.cat([Atft.indices().T, torch.zeros(Atft.indices().T.shape[0], 1, dtype=torch.long).fill_(4).to(device)], dim=1)  
    hft_edges = torch.cat([Ahft.indices().T, torch.zeros(Ahft.indices().T.shape[0], 1, dtype=torch.long).fill_(5).to(device)], dim=1)  
    hfh_edges = torch.cat([Ahfh.indices().T, torch.zeros(Ahfh.indices().T.shape[0], 1, dtype=torch.long).fill_(6).to(device)], dim=1)  

    edge_index_path_3 = torch.cat([tfh_edges[:, [0, 1, 2]].T, tft_edges[:, [0, 1, 2]].T, hft_edges[:, [0, 1, 2]].T, hfh_edges[:, [0, 1, 2]].T], dim=1)
    edge_type_path_3 = torch.cat([tfh_edges[:, 3], tft_edges[:, 3], hft_edges[:, 3], hfh_edges[:, 3]], dim=0)
    num_relations_3 = 4

    # Implement all 2-length path
    # Note that since Aht and Ath will be identical under hypergraph setting as the pattern are isomorphic to each other

    Ahh = torch.sparse.mm(EhT, Eh).coalesce()
    Att = torch.sparse.mm(EtT, Et).coalesce()
    Aht = torch.sparse.mm(EhT, Et).coalesce()

    hh_edges = torch.cat([Ahh.indices().T, torch.zeros(Ahh.indices().T.shape[0], 1, dtype=torch.long).fill_(0).to(device)], dim=1)  # head to head
    tt_edges = torch.cat([Att.indices().T, torch.zeros(Att.indices().T.shape[0], 1, dtype=torch.long).fill_(1).to(device)], dim=1)  # tail to tail
    ht_edges = torch.cat([Aht.indices().T, torch.zeros(Aht.indices().T.shape[0], 1, dtype=torch.long).fill_(2).to(device)], dim=1)  # head to tail
    
    edge_index_path_2 = torch.cat([hh_edges[:, [0, 1]].T, tt_edges[:, [0, 1]].T, ht_edges[:, [0, 1]].T], dim=1)
    edge_type_path_2 = torch.cat([hh_edges[:, 2], tt_edges[:, 2], ht_edges[:, 2]], dim=0)
    num_relations_2 = 3

    expanded_binary_edge_index = torch.zeros((max_arity, edge_index_path_2.size(1)), device = device,dtype=torch.long).fill_(-1)  # expand the arity to max_arity, -1 is padding node
    expanded_binary_edge_index[:2, :] = edge_index_path_2 


    # Combine all edges
    rel_hypergraph = Data(
        edge_index=torch.cat([expanded_binary_edge_index,edge_index_path_3], dim=1), 
        edge_type=torch.cat([edge_type_path_2,edge_type_path_3], dim=0),
        num_nodes=num_rels, 
        num_relations=num_relations_2 + num_relations_3
    )

    graph.relation_hypergraph = rel_hypergraph
    return graph


# ----- TRIX relation graph () ----- #

def build_trix_relation_graph(graph):
    edge_index, edge_type = graph.edge_index, graph.edge_type
    num_node, num_relation = graph.num_nodes, graph.num_relations
    device = edge_index.device

    node_degree = degree(edge_index[1], num_nodes = num_node) + 1
    
    relation_adj = {}
    head_set = {}
    tail_set = {}

    index_hh = [[], [], []]
    value_hh = []

    index_ht = [[], [], []]
    value_ht = []

    index_th = [[], [], []]
    value_th = []

    index_tt = [[], [], []]
    value_tt = []

    for k in range(len(edge_index[0])):
        h = edge_index[0][k].item()
        t = edge_index[1][k].item()
        r = edge_type[k].item()

        if h in head_set:
            if r in head_set[h]:
                head_set[h][r] += 1
            else:
                head_set[h][r] = 1
        else:
            head_set[h] = {r:1}

        if t in tail_set:
            if r in tail_set[t]:
                tail_set[t][r] += 1
            else:
                tail_set[t][r] = 1
        else:
            tail_set[t] = {r:1}

    for node in head_set:
        heads = head_set[node]
        tails = tail_set[node]

        for r_1 in heads:
            for r_2 in heads:
                if r_1 != r_2:
                    index_hh[0].append(r_1)
                    index_hh[1].append(r_2)
                    index_hh[2].append(node)

            for r_2 in tails:
                index_ht[0].append(r_1)
                index_ht[1].append(r_2)
                index_ht[2].append(node)

        for r_1 in tails:
            for r_2 in tails:
                if r_1 != r_2:
                    index_tt[0].append(r_1)
                    index_tt[1].append(r_2)
                    index_tt[2].append(node)
            for r_2 in heads:
                index_th[0].append(r_1)
                index_th[1].append(r_2)
                index_th[2].append(node)

    relation_adj["hh"] = Data(
        edge_index=torch.Tensor(index_hh[0:2]).to(torch.int64), 
        edge_type=torch.Tensor(index_hh[2]).to(torch.int64),
        num_nodes=num_relation, 
        num_relations=num_node
    )
    relation_adj["ht"] = Data(
        edge_index=torch.Tensor(index_ht[0:2]).to(torch.int64), 
        edge_type=torch.Tensor(index_ht[2]).to(torch.int64),
        num_nodes=num_relation, 
        num_relations=num_node
    )
    relation_adj["th"] = Data(
        edge_index=torch.Tensor(index_th[0:2]).to(torch.int64), 
        edge_type=torch.Tensor(index_th[2]).to(torch.int64),
        num_nodes=num_relation, 
        num_relations=num_node
    )
    relation_adj["tt"] = Data(
        edge_index=torch.Tensor(index_tt[0:2]).to(torch.int64), 
        edge_type=torch.Tensor(index_tt[2]).to(torch.int64),
        num_nodes=num_relation, 
        num_relations=num_node
    )


    graph.relation_adj = relation_adj

    return graph

