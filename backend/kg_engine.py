import yaml, networkx as nx
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class KG:
    def __init__(self):
        data = yaml.safe_load(open(ROOT / "kg" / "kg.yaml"))
        if not data:
            raise RuntimeError("kg/kg.yaml is empty")
        self.ml_map = data["ml_labels"]
        self.g = nx.DiGraph()
        for n in data["nodes"]:
            self.g.add_node(n["id"], **n)
        for s, rel, d in data["edges"]:
            self.g.add_edge(s, d, rel=rel)

    def _labels(self, fid, rel):
        return [self.g.nodes[d]["label"] for _, d, e in self.g.out_edges(fid, data=True) if e["rel"] == rel]

    def _ids(self, fid, rel):
        return [d for _, d, e in self.g.out_edges(fid, data=True) if e["rel"] == rel]

    def fault_label(self, fid):
        return self.g.nodes[fid]["label"] if fid in self.g else str(fid)

    def expected_symptoms(self, fid):
        return [u for u, _, e in self.g.in_edges(fid, data=True) if e["rel"] == "indicates"]

    def best_fault(self, symptoms):
        """symptoms: {symptom_id: confidence 0-1}. Score every FaultMode by matched vs expected."""
        best = None
        for fid, attrs in self.g.nodes(data=True):
            if attrs.get("type") != "FaultMode":
                continue
            exp = self.expected_symptoms(fid)
            if not exp:
                continue
            matched = [s for s in exp if symptoms.get(s, 0) >= 0.4]
            score = round(sum(symptoms.get(s, 0) for s in matched) / len(exp), 2)
            if best is None or score > best[1]:
                best = (fid, score, matched, [s for s in exp if s not in matched])
        return best

    def explain(self, fault_id, top_dev, matched, missing):
        comp, acts = self._labels(fault_id, "affects"), self._labels(fault_id, "fixed_by")
        causes, cons = self._labels(fault_id, "caused_by"), self._labels(fault_id, "can_lead_to")
        exp = self.expected_symptoms(fault_id)
        evidence = ", ".join(f"{f} {z:.1f}σ above baseline" for f, z, *_ in top_dev[:3])
        sym_txt = "; ".join(self.g.nodes[s]["label"] for s in matched)
        miss_txt = "; ".join(self.g.nodes[s]["label"] for s in missing)
        diag = (f"{self.fault_label(fault_id)} at {comp[0] if comp else 'unknown component'}. "
                f"Matched {len(matched)}/{len(exp)} expected symptoms"
                + (f": {sym_txt}." if sym_txt else ".")
                + (f" Not yet seen: {miss_txt}." if missing else "")
                + f" Evidence: {evidence}. Likely cause: {causes[0] if causes else 'unknown'}. "
                f"Recommended: {'; '.join(acts) if acts else 'inspect machine'}. "
                f"If ignored: {cons[0] if cons else 'further damage'}.")
        path = ["M1"] + sorted(matched) + [fault_id] + self._ids(fault_id, "affects") + self._ids(fault_id, "fixed_by")
        return diag, path

    def anomaly_note(self, top_dev):
        evidence = ", ".join(f"{f} {z:.1f}σ" for f, z, *_ in top_dev[:3])
        return (f"Anomaly vs learned baseline ({evidence}) — no fault mode matched yet. "
                f"Watchful waiting, collecting symptoms.")
