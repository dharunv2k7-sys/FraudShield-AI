"""Transaction network graph construction, structural features, and ring extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd


GRAPH_NUMERIC_FEATURES = [
    "shared_device_accounts",
    "shared_ip_accounts",
    "acc_degree",
    "acc_pagerank",
    "acc_clustering",
    "acc_component_size",
    "recipient_in_degree",
    "is_ring_member",
]


@dataclass
class TransactionGraphBuilder:
    """Builds a multi-entity transaction graph and account-interaction network
    to compute structural Graph ML features and extract suspicious subgraphs.
    """

    account_graph: nx.Graph = field(default_factory=nx.Graph)
    device_accounts: Dict[str, Set[str]] = field(default_factory=dict)
    ip_accounts: Dict[str, Set[str]] = field(default_factory=dict)
    recipient_accounts: Dict[str, Set[str]] = field(default_factory=dict)
    account_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "TransactionGraphBuilder":
        """Construct the transaction network from historical/full transaction data."""
        self.account_graph = nx.Graph()
        self.device_accounts = {}
        self.ip_accounts = {}
        self.recipient_accounts = {}

        accounts = df["account_id"].astype(str).tolist()
        devices = df["device_id"].astype(str).tolist()
        ips = df["ip_address"].astype(str).tolist()
        recipients = df["recipient_account_id"].astype(str).tolist()
        amounts = df["amount"].to_numpy(dtype=float)

        for acc in set(accounts):
            self.account_graph.add_node(acc, node_type="account")

        for acc, dev, ip, rec, amt in zip(accounts, devices, ips, recipients, amounts):
            self.device_accounts.setdefault(dev, set()).add(acc)
            self.ip_accounts.setdefault(ip, set()).add(acc)
            self.recipient_accounts.setdefault(rec, set()).add(acc)

            # Direct P2P / account-to-account edge
            if rec.startswith("ACC_") and rec != acc:
                if not self.account_graph.has_node(rec):
                    self.account_graph.add_node(rec, node_type="account")
                if self.account_graph.has_edge(acc, rec):
                    self.account_graph[acc][rec]["weight"] += float(amt)
                    self.account_graph[acc][rec]["tx_count"] += 1
                else:
                    self.account_graph.add_edge(acc, rec, weight=float(amt), tx_count=1, link_type="transfer")

        # Shared device edges (connects accounts sharing devices — strong mule/bot ring signal)
        for dev, acc_set in self.device_accounts.items():
            if 2 <= len(acc_set) <= 40:
                acc_list = sorted(acc_set)
                for i in range(len(acc_list)):
                    for j in range(i + 1, len(acc_list)):
                        u, v = acc_list[i], acc_list[j]
                        if self.account_graph.has_edge(u, v):
                            self.account_graph[u][v]["tx_count"] += 1
                        else:
                            self.account_graph.add_edge(u, v, weight=1.0, tx_count=1, link_type="shared_device")

        # Shared IP edges
        for ip, acc_set in self.ip_accounts.items():
            if 2 <= len(acc_set) <= 40:
                acc_list = sorted(acc_set)
                for i in range(len(acc_list)):
                    for j in range(i + 1, len(acc_list)):
                        u, v = acc_list[i], acc_list[j]
                        if self.account_graph.has_edge(u, v):
                            self.account_graph[u][v]["tx_count"] += 1
                        else:
                            self.account_graph.add_edge(u, v, weight=1.0, tx_count=1, link_type="shared_ip")

        # Compute structural metrics on the account graph
        if self.account_graph.number_of_nodes() > 0:
            pagerank = nx.pagerank(self.account_graph, alpha=0.85) if self.account_graph.number_of_edges() > 0 else {
                n: 1.0 / self.account_graph.number_of_nodes() for n in self.account_graph.nodes()
            }
            clustering = nx.clustering(self.account_graph)
            comp_sizes: Dict[str, int] = {}
            for comp in nx.connected_components(self.account_graph):
                sz = len(comp)
                for node in comp:
                    comp_sizes[node] = sz
        else:
            pagerank, clustering, comp_sizes = {}, {}, {}

        self.account_metrics = {}
        for node in self.account_graph.nodes():
            deg = float(self.account_graph.degree(node))
            c_sz = float(comp_sizes.get(node, 1))
            clust = float(clustering.get(node, 0.0))
            self.account_metrics[node] = {
                "acc_degree": deg,
                "acc_pagerank": float(pagerank.get(node, 0.0) * 1000.0),
                "acc_clustering": clust,
                "acc_component_size": c_sz,
                "is_ring_member": float(deg >= 2 and (c_sz >= 3 or clust > 0.25)),
            }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return transaction-aligned structural graph features."""
        n = len(df)
        shared_dev = np.ones(n, dtype=float)
        shared_ip = np.ones(n, dtype=float)
        acc_deg = np.zeros(n, dtype=float)
        acc_pr = np.zeros(n, dtype=float)
        acc_clust = np.zeros(n, dtype=float)
        acc_comp = np.ones(n, dtype=float)
        rec_indeg = np.ones(n, dtype=float)
        is_ring = np.zeros(n, dtype=float)

        accounts = df["account_id"].astype(str).tolist()
        devices = df["device_id"].astype(str).tolist()
        ips = df["ip_address"].astype(str).tolist()
        recipients = df["recipient_account_id"].astype(str).tolist()

        for i in range(n):
            acc = accounts[i]
            dev = devices[i]
            ip = ips[i]
            rec = recipients[i]

            dev_cnt = len(self.device_accounts.get(dev, {acc}))
            ip_cnt = len(self.ip_accounts.get(ip, {acc}))
            shared_dev[i] = float(dev_cnt)
            shared_ip[i] = float(ip_cnt)
            rec_indeg[i] = float(len(self.recipient_accounts.get(rec, {acc})))

            m = self.account_metrics.get(acc)
            if m is not None:
                acc_deg[i] = m["acc_degree"]
                acc_pr[i] = m["acc_pagerank"]
                acc_clust[i] = m["acc_clustering"]
                acc_comp[i] = m["acc_component_size"]
                is_ring[i] = float(m["is_ring_member"] > 0.5 or dev_cnt >= 3 or ip_cnt >= 3)
            else:
                is_ring[i] = float(dev_cnt >= 3 or ip_cnt >= 3)

        return pd.DataFrame(
            {
                "shared_device_accounts": shared_dev,
                "shared_ip_accounts": shared_ip,
                "acc_degree": acc_deg,
                "acc_pagerank": acc_pr,
                "acc_clustering": acc_clust,
                "acc_component_size": acc_comp,
                "recipient_in_degree": rec_indeg,
                "is_ring_member": is_ring,
            }
        )

    def build_account_node_table(self, df: pd.DataFrame, tx_risk_scores: np.ndarray | None = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """Build ordered account nodes, normalized node feature matrix, and adjacency edges
        for the PyTorch GraphSAGE neural network.
        """
        node_ids = sorted(self.account_graph.nodes())
        node_idx = {nid: i for i, nid in enumerate(node_ids)}

        # Aggregate transaction-level behavioral signals per account
        work = df.copy()
        if tx_risk_scores is not None:
            work["_risk"] = tx_risk_scores

        acc_grp = work.groupby("account_id", sort=False)
        tx_counts = acc_grp["amount"].count().to_dict()
        mean_amt = np.log1p(acc_grp["amount"].mean()).to_dict()
        max_amt = np.log1p(acc_grp["amount"].max()).to_dict()
        intl_rate = acc_grp["is_international"].mean().to_dict()
        unique_devs = acc_grp["device_id"].nunique().to_dict()
        unique_ips = acc_grp["ip_address"].nunique().to_dict()
        unique_ctrys = acc_grp["country"].nunique().to_dict()

        feat_rows = []
        for nid in node_ids:
            m = self.account_metrics.get(nid, {})
            # Max shared device/ip exposure for this account
            acc_rows = work[work["account_id"] == nid]
            max_shared_dev = max((len(self.device_accounts.get(d, {nid})) for d in acc_rows["device_id"].astype(str)), default=1)
            max_shared_ip = max((len(self.ip_accounts.get(ip, {nid})) for ip in acc_rows["ip_address"].astype(str)), default=1)
            night_rate = float(pd.to_datetime(acc_rows["timestamp"]).dt.hour.between(0, 5).mean()) if len(acc_rows) else 0.0

            feat_rows.append(
                [
                    np.log1p(float(tx_counts.get(nid, 0))),
                    float(mean_amt.get(nid, 0.0)),
                    float(max_amt.get(nid, 0.0)),
                    float(intl_rate.get(nid, 0.0)),
                    float(unique_devs.get(nid, 1)),
                    float(unique_ips.get(nid, 1)),
                    float(unique_ctrys.get(nid, 1)),
                    night_rate,
                    float(max_shared_dev),
                    float(max_shared_ip),
                    float(m.get("acc_degree", 0.0)),
                    float(m.get("acc_pagerank", 0.0)),
                    float(m.get("acc_clustering", 0.0)),
                    float(m.get("acc_component_size", 1.0)),
                ]
            )

        X_nodes = np.asarray(feat_rows, dtype=np.float32)

        # Build symmetric normalized edge index [2, E] with self-loops
        edges: List[Tuple[int, int]] = [(i, i) for i in range(len(node_ids))]
        for u, v in self.account_graph.edges():
            if u in node_idx and v in node_idx:
                ui, vi = node_idx[u], node_idx[v]
                edges.append((ui, vi))
                edges.append((vi, ui))
        edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
        return node_ids, X_nodes, edge_index


def extract_suspicious_network(
    df: pd.DataFrame,
    scores: np.ndarray,
    min_risk_score: float = 0.55,
    max_transactions: int = 120,
) -> Dict[str, Any]:
    """Build a multi-entity interactive subgraph (Accounts, Merchants/Recipients, Devices, IPs)
    around the highest-risk transactions for network visualization.
    """
    work = df.copy()
    work["fraud_probability"] = scores
    suspicious = work[work["fraud_probability"] >= min_risk_score].sort_values(
        "fraud_probability", ascending=False
    ).head(max_transactions)

    if suspicious.empty:
        suspicious = work.sort_values("fraud_probability", ascending=False).head(min(40, len(work)))

    G = nx.Graph()
    for _, row in suspicious.iterrows():
        acc = str(row["account_id"])
        rec = str(row["recipient_account_id"])
        dev = str(row["device_id"])
        ip = str(row["ip_address"])
        prob = float(row["fraud_probability"])
        amt = float(row["amount"])
        ftype = str(row.get("fraud_type", "flagged"))

        if not G.has_node(acc):
            G.add_node(acc, kind="account", risk=prob, label=acc, tx_count=1, total_amount=amt)
        else:
            G.nodes[acc]["risk"] = max(G.nodes[acc]["risk"], prob)
            G.nodes[acc]["tx_count"] += 1
            G.nodes[acc]["total_amount"] += amt

        rec_kind = "account" if rec.startswith("ACC_") else "merchant"
        if not G.has_node(rec):
            G.add_node(rec, kind=rec_kind, risk=prob * 0.9, label=rec, tx_count=1, total_amount=amt)
        else:
            G.nodes[rec]["risk"] = max(G.nodes[rec]["risk"], prob * 0.9)
            G.nodes[rec]["tx_count"] += 1
            G.nodes[rec]["total_amount"] += amt

        if not G.has_node(dev):
            G.add_node(dev, kind="device", risk=prob * 0.85, label=dev, tx_count=1, total_amount=0.0)
        else:
            G.nodes[dev]["risk"] = max(G.nodes[dev]["risk"], prob * 0.85)
            G.nodes[dev]["tx_count"] += 1

        if not G.has_node(ip):
            G.add_node(ip, kind="ip", risk=prob * 0.8, label=f"IP:{ip}", tx_count=1, total_amount=0.0)
        else:
            G.nodes[ip]["risk"] = max(G.nodes[ip]["risk"], prob * 0.8)
            G.nodes[ip]["tx_count"] += 1

        G.add_edge(acc, rec, relation="transacted_with", amount=amt, risk=prob, fraud_type=ftype)
        G.add_edge(acc, dev, relation="used_device", amount=0.0, risk=prob, fraud_type=ftype)
        G.add_edge(acc, ip, relation="from_ip", amount=0.0, risk=prob, fraud_type=ftype)

    pos = nx.spring_layout(G, seed=42, k=0.55, iterations=55) if len(G) > 0 else {}
    nodes_out = []
    for node_id, attrs in G.nodes(data=True):
        x, y = pos.get(node_id, (0.0, 0.0))
        nodes_out.append(
            {
                "id": node_id,
                "label": attrs["label"],
                "kind": attrs["kind"],
                "risk": round(float(attrs["risk"]), 4),
                "degree": int(G.degree(node_id)),
                "tx_count": int(attrs["tx_count"]),
                "total_amount": round(float(attrs["total_amount"]), 2),
                "x": float(x),
                "y": float(y),
            }
        )

    edges_out = []
    for u, v, attrs in G.edges(data=True):
        edges_out.append(
            {
                "source": u,
                "target": v,
                "relation": attrs["relation"],
                "amount": round(float(attrs["amount"]), 2),
                "risk": round(float(attrs["risk"]), 4),
                "fraud_type": attrs["fraud_type"],
            }
        )

    # Identify top suspicious connected components (rings)
    rings = []
    for comp_idx, comp in enumerate(sorted(nx.connected_components(G), key=len, reverse=True)[:8]):
        acc_members = sorted([n for n in comp if G.nodes[n]["kind"] == "account"])
        if len(acc_members) >= 2:
            avg_risk = float(np.mean([G.nodes[n]["risk"] for n in comp]))
            rings.append(
                {
                    "ring_id": f"RING_{comp_idx + 1:02d}",
                    "size": len(comp),
                    "accounts": acc_members,
                    "avg_risk": round(avg_risk, 4),
                }
            )

    return {
        "nodes": nodes_out,
        "edges": edges_out,
        "rings": rings,
        "summary": {
            "total_nodes": len(nodes_out),
            "total_edges": len(edges_out),
            "detected_rings": len(rings),
        },
    }
