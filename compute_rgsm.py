
import argparse
import csv
from collections import defaultdict
import torch
from build_relation_graphs import build_ultra_relation_graph, build_motif_relation_hypergraph, build_trix_relation_graph
import datasets as ultra_datasets
from collections import defaultdict
from typing import Dict, List, Tuple
import time


BENCHMARKS = {
    "inductive_e_r": [   # 23 graphs
        ("IngramFB-25",   "FBIngram",  {"version": "25"}),
        ("IngramFB-50",   "FBIngram",  {"version": "50"}),
        ("IngramFB-75",   "FBIngram",  {"version": "75"}),
        ("IngramFB-100",  "FBIngram",  {"version": "100"}),
        ("IngramWiki-25",  "WKIngram", {"version": "25"}),
        ("IngramWiki-50",  "WKIngram", {"version": "50"}),
        ("IngramWiki-75",  "WKIngram", {"version": "75"}),
        ("IngramWiki-100", "WKIngram", {"version": "100"}),
        ("IngramNL-0",   "NLIngram", {"version": "0"}),
        ("IngramNL-25",  "NLIngram", {"version": "25"}),
        ("IngramNL-50",  "NLIngram", {"version": "50"}),
        ("IngramNL-75",  "NLIngram", {"version": "75"}),
        ("IngramNL-100", "NLIngram", {"version": "100"}),
        ("Metafam", "Metafam", {"version": "v1"}),
        ("FBNELL",  "FBNELL",  {"version": "v1"}),
        ("WikiTopicsMT1-tax",    "WikiTopicsMT1", {"version": "tax"}),
        ("WikiTopicsMT1-health", "WikiTopicsMT1", {"version": "health"}),
        ("WikiTopicsMT2-org",    "WikiTopicsMT2", {"version": "org"}),
        ("WikiTopicsMT2-sci",    "WikiTopicsMT2", {"version": "sci"}),
        ("WikiTopicsMT3-art",    "WikiTopicsMT3", {"version": "art"}),
        ("WikiTopicsMT3-infra",  "WikiTopicsMT3", {"version": "infra"}),
        ("WikiTopicsMT4-sci",    "WikiTopicsMT4", {"version": "sci"}),
        ("WikiTopicsMT4-health", "WikiTopicsMT4", {"version": "health"}),
    ],
    "inductive_e": [     # 18 graphs
        ("FB15k237Ind-v1", "FB15k237Inductive", {"version": "v1"}),
        ("FB15k237Ind-v2", "FB15k237Inductive", {"version": "v2"}),
        ("FB15k237Ind-v3", "FB15k237Inductive", {"version": "v3"}),
        ("FB15k237Ind-v4", "FB15k237Inductive", {"version": "v4"}),
        ("WN18RRInd-v1", "WN18RRInductive", {"version": "v1"}),
        ("WN18RRInd-v2", "WN18RRInductive", {"version": "v2"}),
        ("WN18RRInd-v3", "WN18RRInductive", {"version": "v3"}),
        ("WN18RRInd-v4", "WN18RRInductive", {"version": "v4"}),
        ("NELLInd-v1", "NELLInductive", {"version": "v1"}),
        ("NELLInd-v2", "NELLInductive", {"version": "v2"}),
        ("NELLInd-v3", "NELLInductive", {"version": "v3"}),
        ("NELLInd-v4", "NELLInductive", {"version": "v4"}),
        ("ILPC22-small", "ILPC2022", {"version": "small"}),
        ("ILPC22-large", "ILPC2022", {"version": "large"}),
        ("HM-1k",     "HM", {"version": "1k"}),
        ("HM-3k",     "HM", {"version": "3k"}),
        ("HM-5k",     "HM", {"version": "5k"}),
        ("HM-Indigo", "HM", {"version": "indigo"}),
    ],
    "transductive": [    # 15 graphs 
        ("FB15k237",       "FB15k237",       {}),
        ("WN18RR",         "WN18RR",         {}),
        ("CoDExSmall",     "CoDExSmall",     {}),
        ("CoDExMedium",    "CoDExMedium",    {}),
        ("CoDExLarge",     "CoDExLarge",     {}),
        ("NELL995",        "NELL995",        {}),
        ("YAGO310",        "YAGO310",        {}),
        ("ConceptNet100k", "ConceptNet100k", {}),
        ("DBpedia100k",    "DBpedia100k",    {}),
        ("FB15k237_10", "FB15k237_10",     {}),
        ("FB15k237_20", "FB15k237_20",     {}),
        ("FB15k237_50", "FB15k237_50",     {}),
        # ("AristoV4",       "AristoV4",       {}),
        ("Hetionet",       "Hetionet",       {}),
        ("WDsinger",       "WDsinger",       {}),
        ("NELL23k",        "NELL23k",        {}),
    ],
}

def relational_wl_num_colors(edge_index: torch.Tensor,
                             edge_type: torch.Tensor,
                             num_nodes: int,
                             max_iters: int = 50) -> int:
    """
    Run 1-RWL on a (multi-)relational graph until color partition stabilizes.
    Returns |RWL(G_rel)| — the number of distinct colors at convergence.

    Each node's color at iter k+1 is the hash of:
        (color_k(v), sorted multiset of (edge_type, color_k(u)) for u in N(v))
    """
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    etypes = edge_type.tolist()

    # Group neighbors by source node, keeping the relation type
    nbrs = defaultdict(list)  # v -> list of (r, u)
    for s, d, r in zip(src, dst, etypes):
        nbrs[s].append((r, d))

    # Initialize all nodes with the same color (uniform initialization)
    colors = [0] * num_nodes
    prev_num_colors = 1

    for _ in range(max_iters):
        signatures = []
        for v in range(num_nodes):
            sig = (colors[v], tuple(sorted((r, colors[u]) for r, u in nbrs[v])))
            signatures.append(sig)

        sig_to_id = {}
        new_colors = [0] * num_nodes
        for v, sig in enumerate(signatures):
            if sig not in sig_to_id:
                sig_to_id[sig] = len(sig_to_id)
            new_colors[v] = sig_to_id[sig]

        num_colors = len(sig_to_id)
        if num_colors == prev_num_colors:
            break
        colors = new_colors
        prev_num_colors = num_colors

    return prev_num_colors

def relational_wl_hypergraph(hyperedges: torch.Tensor, num_nodes: int, max_iters: int = 50):
    """
    Hypergraph variant of relational WL.
    Node color update:
        c_{k+1}(v) = hash( c_k(v), sorted multiset of
                           (motif_type, sorted tuple of c_k(u) for u in he\{v})
                           for he containing v ) )
    """
    incident = defaultdict(list)  # v -> list of (motif_type, frozenset)
    for mt, rs in hyperedges:
        for v in rs:
            incident[v].append((mt, rs))

    colors = [0] * num_nodes
    prev = 1
    for _ in range(max_iters):
        new_sigs = []
        for v in range(num_nodes):
            msgs = []
            for mt, rs in incident[v]:
                others = tuple(sorted(colors[u] for u in rs if u != v))
                msgs.append((mt, others))
            new_sigs.append((colors[v], tuple(sorted(msgs))))
        sig_to_id = {}
        new_colors = []
        for sig in new_sigs:
            if sig not in sig_to_id:
                sig_to_id[sig] = len(sig_to_id)
            new_colors.append(sig_to_id[sig])
        if len(sig_to_id) == prev:
            break
        colors = new_colors
        prev = len(sig_to_id)
    return prev

def trix_wl_num_colors(graph, num_nodes, max_iters: int = 50):
    """
    Run typed weighted 1-rWL on TRIX's relation graph until color partition
    stabilizes. Returns |WL(G_rel)| — the number of distinct colors at
    convergence.

    Expects `graph` to be the output of build_relation_graph, i.e. a Data
    object with:
        - num_relations : |R|
        - relation_adj  : dict with keys 'hh', 'ht', 'th', 'tt', each a
                          Data object whose edge_index is (r1, r2) pairs
                          on R and whose edge_type stores the witnessing
                          entity ID.
    """
    num_relations = num_nodes

    # Group typed edges: grouped[r1][(r_type, r2)] = list of witnessing entities
    grouped = defaultdict(lambda: defaultdict(list))
    for r_type in ("hh", "ht", "th", "tt"):
        data = graph.relation_adj[r_type]
        src = data.edge_index[0].tolist()
        dst = data.edge_index[1].tolist()
        ent = data.edge_type.tolist()
        for r1, r2, v in zip(src, dst, ent):
            grouped[r1][(r_type, r2)].append(v)

    # Collapse witnesses into canonical sorted tuples
    canonical_nbrs = {
        r1: [(r_type, r2, tuple(sorted(vs)))
             for (r_type, r2), vs in kr2_dict.items()]
        for r1, kr2_dict in grouped.items()
    }

    colors = [0] * num_relations
    prev_num_colors = 1

    for _ in range(max_iters):
        signatures = []
        for r1 in range(num_relations):
            sig = (colors[r1],
                   tuple(sorted((r_type, colors[r2], witnesses)
                                for r_type, r2, witnesses
                                in canonical_nbrs.get(r1, []))))
            signatures.append(sig)

        sig_to_id = {}
        new_colors = [0] * num_relations
        for r1, sig in enumerate(signatures):
            if sig not in sig_to_id:
                sig_to_id[sig] = len(sig_to_id)
            new_colors[r1] = sig_to_id[sig]

        num_colors = len(sig_to_id)
        if num_colors == prev_num_colors:
            break
        colors = new_colors
        prev_num_colors = num_colors

    return prev_num_colors

def compute_rgsm_for_ultra(data, max_iter: int = 50) -> dict:
    """
    Given a PyG Data object from an ULTRA dataset, lift it to G_rel using
    ULTRA's build_relation_graph (h2h/h2t/t2h/t2t motifs), run RWL, and
    return RGSM along with intermediate quantities.
    """

    data = build_ultra_relation_graph(data)
    rel_graph = data.relation_graph

    num_relations = int(data.num_relations)            # |R| (incl. inverses)
    rel_edge_index = rel_graph.edge_index              # edges in G_rel
    rel_edge_type = rel_graph.edge_type                # one of {h2h, h2t, t2h, t2t}

    num_colors = relational_wl_num_colors(
        rel_edge_index, rel_edge_type, num_nodes=num_relations, max_iters=max_iter
    )

    if num_relations <= 1:
        rgsm = 0.0
    else:
        rgsm = 1.0 - (num_colors - 1) / (num_relations - 1)

    return {"num_colors": num_colors, "rgsm": rgsm}

def compute_rgsm_for_motif(data, max_iter: int = 50) -> dict:
    if not hasattr(data, "device") or data.device is None:
        data.device = data.edge_index.device

    data = build_motif_relation_hypergraph(data, max_arity=3)
    hg = data.relation_hypergraph
    num_relations = int(data.num_relations)

    hyperedges = []
    ei = hg.edge_index.cpu().tolist()
    et = hg.edge_type.cpu().tolist()
    for i, mt in enumerate(et):
        nodes = frozenset(n for n in (ei[0][i], ei[1][i], ei[2][i]) if n != -1)
        if len(nodes) >= 2:
            hyperedges.append((mt, nodes))

    num_colors = relational_wl_hypergraph(hyperedges, num_nodes=num_relations, max_iters=max_iter)
    rgsm = 0.0 if num_relations <= 1 else 1.0 - (num_colors - 1) / (num_relations - 1)
    return {"num_colors": num_colors, "rgsm": rgsm}

def compute_rgsm_for_trix(data, max_iter: int = 50) -> dict:
    data = build_trix_relation_graph(data)
    num_relations = int(data.num_relations)
    num_colors = trix_wl_num_colors(data, num_nodes=num_relations, max_iters=max_iter)
    rgsm = 0.0 if num_relations <= 1 else 1.0 - (num_colors - 1) / (num_relations - 1)
    return {"num_colors": num_colors, "rgsm": rgsm}


def load_dataset(class_name: str, kwargs: dict, root: str):
    """Instantiate an ULTRA dataset by class name with extra kwargs."""
    if not hasattr(ultra_datasets, class_name):
        raise AttributeError(f"ultra.datasets has no class '{class_name}'")
    cls = getattr(ultra_datasets, class_name)
    return cls(root=root, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="kg-datasets/",
                        help="ULTRA datasets root directory")
    parser.add_argument("--dataset_type", default="inductive_e_r", choices=BENCHMARKS.keys(),
                        help="Which benchmark setting to run")
    parser.add_argument("--model_type", default="ULTRA", choices=["ULTRA", "MOTIF", "TRIX"],
                        help="Which relation graph construction and WL variant to use for RGSM computation")
    parser.add_argument("--max_iter", type=int, default=50,
                        help="Max iterations for WL to run before convergence")
    parser.add_argument("--output", default="rgsm_results.csv")
    args = parser.parse_args()

    rows = []
    benchmarks = [args.dataset_type]
    for setting, entries in BENCHMARKS.items():
        if setting not in benchmarks:
            continue
        for display_name, class_name, kwargs in entries:
            try:
                ds = load_dataset(class_name, kwargs, root=args.root)
                inf_data = ds[len(ds) - 1]   # last split = inference graph
                num_edges = int(inf_data.num_edges)
                num_relations = int(inf_data.num_relations)
                start = time.perf_counter()
                if args.model_type == "ULTRA":
                    stats = compute_rgsm_for_ultra(inf_data, max_iter=args.max_iter)
                    
                elif args.model_type == "MOTIF":
                    stats = compute_rgsm_for_motif(inf_data)
                    
                elif args.model_type == "TRIX":
                    stats = compute_rgsm_for_trix(inf_data, max_iter=args.max_iter)
                end = time.perf_counter()
                calc_time = end-start
                    

            except Exception as e:
                print(f"[FAIL] {display_name} ({class_name}, {kwargs}): {e}")
                continue

            row = {
                "model_type": args.model_type,
                "setting": setting,
                "key": display_name,
                "dataset": f'{class_name}:{kwargs["version"] if "version" in kwargs else ""}',
                "num_edges": num_edges,
                "num_relations": num_relations,
                f"RWL_{args.model_type}": stats['num_colors'],
                f"RGSM_{args.model_type}": stats["rgsm"],
                f"calc_time": calc_time
            }
            rows.append(row)

            print(f"{setting:14s}  {display_name:22s}"
                  f"|R| = {num_relations:4d}, "
                  f"|RWL| = {stats['num_colors']:4d}, "
                  f"RGSM = {stats['rgsm']:.4f},"
                  f"calc_time: {calc_time}"
                  f""
                  )   

    # Write CSV
    if rows:
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()