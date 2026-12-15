"""Minimal robustness patch of the original, working HGT implementation.

This version deliberately preserves the original computations on supported
inputs: parameter names, construction/initialization order, unnormalized
attention, edge-only edge-state update, attention scale, reduction order,
output-projection mean, disabled dropout, and graph feature side effects.

Node messages combine source and optional edge contributions:
    a_source * v_source + a_edge * v_edge
The recurrent EDGE state keeps the original update:
    ea_linear(flatten(a_edge * v_edge))
It does not add the source message directly to the next edge state.

Missing edge entries in in_dim, missing/None runtime features, and [E, 0]
tensors select the source-only node-message path. A feature-bearing relation
must have a positive output width declared in out_dim. A supplied empty edge
tensor is propagated with the correct next-layer shape.

For fidelity to the original, a declared relation with zero edges sends no
messages, but its a_linear still participates in the target's final projection
mean. Excluding that projection is a separate architectural ablation.

Likewise, the original attention denominator sqrt(out_dim[etype]) is retained
where defined. Only featureless relations without an edge output width fall
back to sqrt(out_dim[dsttype]). Changing this scale is a separate ablation.

No learned self-projection has been added. Nodes with no incoming messages
within a destination type follow the original zero-aggregate-plus-bias update.
A type that has no usable destination relation at all uses an identity fallback
if its input/output widths match, and a zero output otherwise. The original
did not define a fresh output for those source-only types.

Relation names must be unique, as required by the original parameter layout.
Existing original checkpoints remain compatible when their schema is unchanged.
The previous rewritten version's renamed parameters are a different layout.
"""

import dgl
import math
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F

def cross_reduce_func(flist):
    if not flist:
        raise ValueError("Cannot reduce an empty list without an output shape.")
    return torch.mean(torch.stack(flist, dim=0), dim=0)


def _propagated_dims(raw_in_dim, dims, nodes, edges):
    """Keep featureless relations featureless throughout a stack."""
    feature_types = {edge for _, edge, _ in edges if raw_in_dim.get(edge, 0) > 0}
    return {key: value for key, value in dims.items()
            if key in nodes or key in feature_types}



class HGTEdgeLayer(nn.Module):
    def __init__(self, in_dim, out_dim, nodes, edges, n_heads, dropout = 0.2, use_norm = False):
        super(HGTEdgeLayer, self).__init__()

        self.in_dim        = in_dim
        self.out_dim       = out_dim
        self.n_heads       = n_heads
        self.d_k           = {key: max((out_dim[key]), 1) for key in out_dim}
        self.sqrt_dk       = {key: math.sqrt(value) for key, value in self.d_k.items()}
        
        # print(f"Sqrt DK: {self.sqrt_dk.keys()}")
        self.nodes       = nodes
        self.edges       = edges
        self.num_types = len(nodes)
        self.num_relations = len(edges)
        if len({edge for _, edge, _ in edges}) != len(edges):
            raise ValueError("Use unique relation names to preserve the original parameter layout.")
        if n_heads < 1:
            raise ValueError("n_heads must be positive.")
        self.feature_types = {edge for _, edge, _ in edges if in_dim.get(edge, 0) > 0}
        for edge in self.feature_types:
            if out_dim.get(edge, 0) <= 0:
                raise ValueError(f"Feature-bearing relation {edge!r} needs a positive out_dim entry.")
        
        self.k_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(in_dim[source], out_dim[target] * self.n_heads) for source, edge, target in self.edges
            }
        )
        for i, key in enumerate(self.k_linears):
            nn.init.xavier_normal_(self.k_linears[key].weight)
            nn.init.zeros_(self.k_linears[key].bias)
            
            # print(key)
            # if key == 'agent_to_agent_select':
            #     print(f"Weight: {key} - {self.k_linears[key].weight}")
        
        self.q_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(in_dim[target], out_dim[target] * self.n_heads) for source, edge, target in self.edges
            }
        )
        for key in self.q_linears:
            nn.init.xavier_normal_(self.q_linears[key].weight)
            nn.init.zeros_(self.q_linears[key].bias)
            
        self.v_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(in_dim[source], out_dim[target] * self.n_heads) for source, edge, target in self.edges
            }
        )
        for key in self.v_linears:
            nn.init.xavier_normal_(self.v_linears[key].weight)
            nn.init.zeros_(self.v_linears[key].bias)
        
        # equivalent of k
        self.e_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(in_dim[edge], out_dim[edge] * self.n_heads) for source, edge, target in self.edges if edge in self.feature_types
            }
        )
        for key in self.e_linears:
            nn.init.xavier_normal_(self.e_linears[key].weight)
            nn.init.zeros_(self.e_linears[key].bias)
            
        # equivalent of v
        self.ev_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(in_dim[edge], out_dim[edge] * self.n_heads) for source, edge, target in self.edges if edge in self.feature_types
            }
        )
        for key in self.ev_linears:
            nn.init.xavier_normal_(self.ev_linears[key].weight)
            nn.init.zeros_(self.ev_linears[key].bias)
        
        self.a_linears   = nn.ModuleDict(
            {
                edge: nn.Linear(out_dim[target] * self.n_heads, out_dim[target]) for source, edge, target in self.edges
            }
        )
        for key in self.a_linears:
            nn.init.xavier_normal_(self.a_linears[key].weight)
            nn.init.zeros_(self.a_linears[key].bias)
            
        self.ea_linears  = nn.ModuleDict(
            {
                edge: nn.Linear(out_dim[target] * self.n_heads, out_dim[edge]) for source, edge, target in self.edges if edge in self.feature_types
            }
        )
        for key in self.ea_linears:
            nn.init.xavier_normal_(self.ea_linears[key].weight)
            nn.init.zeros_(self.ea_linears[key].bias)
        
        if use_norm:
            self.norms       = nn.ModuleDict(
                {
                    edge: nn.LayerNorm(out_dim[target]) for source, edge, target in self.edges
                }
            )
            self.norms_e     = nn.ModuleDict(
                {
                    edge: nn.LayerNorm(out_dim[edge]) for source, edge, target in self.edges if edge in self.feature_types
                }
            )
        self.use_norm    = use_norm
            
        # The Relation Primitive is a learnable parameter for each edge based on the edge type for multi-head attention
        self.relation_pri = nn.ParameterDict({
            edge: nn.Parameter(torch.ones(1, self.n_heads)) for _, edge, _ in self.edges
        })
        self.relation_att = nn.ParameterDict({
            edge: nn.Parameter(torch.Tensor(1, n_heads, self.out_dim[target], self.out_dim[target])) for _, edge, target in self.edges
        })
        self.relation_msg = nn.ParameterDict({
            edge: nn.Parameter(torch.Tensor(1, n_heads, self.out_dim[target], self.out_dim[target])) for _, edge, target in self.edges
        })
        
        self.relation_edge = nn.ParameterDict({
            edge: nn.Parameter(torch.Tensor(1, n_heads, self.out_dim[edge], self.out_dim[target])) for _, edge, target in self.edges if edge in self.feature_types
        })
        self.relation_edge_msg = nn.ParameterDict({
            edge: nn.Parameter(torch.Tensor(1, n_heads, self.out_dim[edge], self.out_dim[target])) for _, edge, target in self.edges if edge in self.feature_types
        })
        
        for key in self.relation_pri:
            nn.init.xavier_normal_(self.relation_pri[key])
        for key in self.relation_att:
            nn.init.xavier_normal_(self.relation_att[key])
        for key in self.relation_msg:
            nn.init.xavier_normal_(self.relation_msg[key])
        
        for key in self.relation_edge:
            nn.init.xavier_normal_(self.relation_edge[key])
        for key in self.relation_edge_msg:
            nn.init.xavier_normal_(self.relation_edge_msg[key])
        
        # self.skip           = nn.Parameter(torch.ones(num_types))
        # self.drop           = nn.Dropout(dropout)
        
        self.activation    = F.leaky_relu
        # self.activation    = F.mish
        
    def edge_attention(self, edges, has_edge_features=True):
        # print("Edge Attention", edges._etype, edges.data.keys())
        etype = edges._etype[1]
        # Preserve the original scale; use a node width only when no edge width exists.
        scale = self.sqrt_dk.get(etype, self.sqrt_dk[edges._etype[2]])
        
        relation_att = self.relation_att[etype]
        relation_pri = self.relation_pri[etype]
        relation_msg = self.relation_msg[etype]
        key   = torch.bmm(edges.src['k'].transpose(1,0), relation_att.squeeze(0)).transpose(1,0)
        att   = (edges.dst['q'] * key).sum(dim=-1) * relation_pri / scale
        val   = torch.bmm(edges.src['v'].transpose(1,0), relation_msg.squeeze(0)).transpose(1,0)
        
        if has_edge_features and etype in self.feature_types:
            relation_edge = self.relation_edge[etype]
            relation_edge_msg = self.relation_edge_msg[etype]
            edg = torch.bmm(edges.data['ek'].transpose(1,0), relation_edge.squeeze(0)).transpose(1,0)
            att_edge = (edges.dst['q'] * edg).sum(dim=-1) * relation_pri / scale
            edge_val = torch.bmm(edges.data['ev'].transpose(1,0), relation_edge_msg.squeeze(0)).transpose(1,0)
        else:
            att_edge = torch.zeros_like(att)
            edge_val = torch.zeros_like(val)
        
        # Preserve every head. No softmax over heads.
        edge_heads = att_edge.unsqueeze(-1) * edge_val

        a_e = F.softmax(att_edge, dim=-1)
        # h_edge = torch.sum(a_e.unsqueeze(dim = -1) * edge_val, dim=1)
        h_edge = a_e.unsqueeze(dim = -1) * edge_val # no sum here, we want to keep the edge representation for each edge, not aggregate it yet to all ae_linear to run
        edges.data['h_edge'] = h_edge

        # print(etype, key.shape, att.shape, val.shape, h_edge.shape)
        # print("Edge Attention", att, val)
        return {'a': att, 'v': val, 'ea': att_edge, 'ev': edge_val, 'edge_heads': edge_heads}
        
        # # print("Edge Attention", att, val)
        # return {'a': att, 'v': val}
    
    def message_func(self, edges):
        # print("Message Passing", edges._etype, edges.data.keys())
        return {'v': edges.data['v'], 'a': edges.data['a'], 'ea': edges.data['ea'], 'ev': edges.data['ev'], 'edge_heads': edges.data['edge_heads']}
        # return {'v': edges.data['v'], 'a': edges.data['a']}
    
    def reduce_func(self, nodes):
        dsttype = nodes._ntype
        # Do not softmax. This is intentionally left out to allow for more flexibility in the model. This allows negative and 0 attention along with larger weights for certain edges. This is a design choice and not an error.
        att = nodes.mailbox['a'] # F.softmax(nodes.mailbox['a'], dim=-1)
        att_edge = nodes.mailbox['ea'] # F.softmax(nodes.mailbox['ea'], dim=-1)
        h   = torch.sum(att.unsqueeze(dim = -1) * nodes.mailbox['v'], dim=1) + torch.sum(att_edge.unsqueeze(dim=-1) * nodes.mailbox['ev'], dim=1) # .unsqueeze(1)
        
        return {'t': h.view(-1, self.n_heads * self.out_dim[dsttype])}
        
    
    def forward(self, G, node_dict, edge_dict=None):
        edge_dict = {} if edge_dict is None else edge_dict
        graph_relations = set(G.canonical_etypes)
        prepared = []
        message_relations = []
        message_targets = set()
        feature_inputs = {}

        for srctype, etype, dsttype in self.edges:
            relation = (srctype, etype, dsttype)
            if (relation not in graph_relations or srctype not in node_dict
                    or dsttype not in node_dict):
                continue
            count = G.num_edges(relation)
            features = edge_dict.get(etype) if etype in self.feature_types else None
            if features is not None:
                if not isinstance(features, torch.Tensor):
                    raise TypeError(f"Edge features for {etype!r} must be a tensor or None.")
                if count == 0 and features.numel() == 0:
                    features = features.reshape(0, self.in_dim[etype])
                elif features.ndim != 2 or features.shape[0] != count:
                    raise ValueError(f"Edge features for {etype!r} must have {count} rows.")
                elif features.shape[1] == 0:
                    features = None
                elif features.shape[1] != self.in_dim[etype]:
                    raise ValueError(f"Edge features for {etype!r} need width {self.in_dim[etype]}.")

            # Keep the original projection and evaluation order.
            G.nodes[dsttype].data['q'] = self.q_linears[etype](node_dict[dsttype]).view(-1, self.n_heads, self.out_dim[dsttype])
            G.nodes[srctype].data['k'] = self.k_linears[etype](node_dict[srctype]).view(-1, self.n_heads, self.out_dim[dsttype])
            G.nodes[srctype].data['v'] = self.v_linears[etype](node_dict[srctype]).view(-1, self.n_heads, self.out_dim[dsttype])
            if features is not None:
                feature_inputs[etype] = features
                if count == 0:
                    # Same empty-input path as before; corrected EDGE width.
                    G.edges[relation].data['ek'] = features.view(0, self.n_heads, self.out_dim[etype])
                    G.edges[relation].data['ev'] = features.view(0, self.n_heads, self.out_dim[etype])
                else:
                    G.edges[relation].data['ek'] = self.e_linears[etype](features).view(-1, self.n_heads, self.out_dim[etype])
                    G.edges[relation].data['ev'] = self.ev_linears[etype](features).view(-1, self.n_heads, self.out_dim[etype])

            G.apply_edges(partial(self.edge_attention, has_edge_features=features is not None), etype=relation)
            prepared.append(relation)
            if count > 0:
                message_relations.append(relation)
                message_targets.add(dsttype)

        if message_relations:
            # Featureless relations still contribute their source-node messages.
            G.multi_update_all(
                {relation: (self.message_func, self.reduce_func) for relation in message_relations},
                cross_reducer='mean',
            )

        # A target with no messages must not read 't' left by a previous call.
        for dsttype in {relation[2] for relation in prepared} - message_targets:
            G.nodes[dsttype].data['t'] = node_dict[dsttype].new_zeros(
                (G.num_nodes(dsttype), self.n_heads * self.out_dim[dsttype])
            )

        updates = {}
        # Preserve the original mean over all prepared output projections,
        # including a projection whose relation currently has zero edges.
        for _, etype, dsttype in prepared:
            trans_out = self.a_linears[etype](G.nodes[dsttype].data['t'].transpose(1, -1))
            if self.use_norm:
                trans_out = self.norms[etype](trans_out)
            updates.setdefault(dsttype, []).append(trans_out)
        for dsttype, relation_outputs in updates.items():
            G.nodes[dsttype].data['h'] = torch.stack(relation_outputs, dim=0).mean(dim=0)

        edge_dict_next = {}
        for _, etype, _ in prepared:
            if etype not in feature_inputs:
                continue
            edge_heads = G.edges[etype].data['edge_heads']
            edge_output = self.ea_linears[etype](edge_heads.flatten(1))
            if self.use_norm:
                edge_output = self.norms_e[etype](edge_output)
            edge_dict_next[etype] = self.activation(edge_output)

        node_dict_next = {}
        for ntype in self.nodes:
            if ntype not in node_dict:
                continue
            if ntype not in updates:
                features = node_dict[ntype]
                G.nodes[ntype].data['h'] = (
                    features if features.shape[1] == self.out_dim[ntype]
                    else features.new_zeros((features.shape[0], self.out_dim[ntype]))
                )
            node_dict_next[ntype] = self.activation(G.nodes[ntype].data['h'])
        return node_dict_next, edge_dict_next
                
    def __repr__(self):
        return '{}(in_dim={}, out_dim={}, num_types={}, num_relations={})'.format(
            self.__class__.__name__, self.in_dim, self.out_dim,
            self.num_types, self.num_relations)

class HGTEdge(nn.Module):
    def __init__(self, nodes, edges, in_dim, hid_dim, out_dim, n_layers, n_heads, use_norm = False):
        super(HGTEdge, self).__init__()
        
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.n_layers = n_layers
        if n_layers < 1:
            raise ValueError("n_layers must be positive.")
        hid_dim = _propagated_dims(in_dim, hid_dim, nodes, edges)
        out_dim = _propagated_dims(in_dim, out_dim, nodes, edges)
        
        self.layers = nn.ModuleList()
        
        if n_layers == 1:
            self.layers.append(HGTEdgeLayer(in_dim, out_dim, nodes, edges, n_heads, use_norm = use_norm))
        else:
            self.layers.append(HGTEdgeLayer(in_dim, hid_dim, nodes, edges, n_heads, use_norm = use_norm))
            for _ in range(n_layers - 2):
                self.layers.append(HGTEdgeLayer(hid_dim, hid_dim, nodes, edges, n_heads, use_norm = use_norm))
            self.layers.append(HGTEdgeLayer(hid_dim, out_dim, nodes, edges, n_heads, use_norm = use_norm))

    def forward(self, G, node_dict, edge_dict=None, output_node=None):
        for layer in self.layers:
            node_dict, edge_dict = layer(G, node_dict, edge_dict)
        return node_dict, edge_dict
    
    def __repr__(self):
        return '{}(n_inp={}, n_hid={}, n_out={}, n_layers={})'.format(
            self.__class__.__name__, self.in_dim, self.hid_dim,
            self.out_dim, self.n_layers)

class HGTEdgeRes(nn.Module):
    def __init__(self, nodes, edges, in_dim, hid_dim, out_dim, n_layers, n_heads, use_norm = False):
        super(HGTEdgeRes, self).__init__()
        
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.n_layers = n_layers
        if n_layers < 1:
            raise ValueError("n_layers must be positive.")
        hid_dim = _propagated_dims(in_dim, hid_dim, nodes, edges)
        out_dim = _propagated_dims(in_dim, out_dim, nodes, edges)
        
        self.res_dim = {}
        for key in hid_dim:
            self.res_dim[key] = hid_dim[key] + in_dim[key]
            
        self.layers = nn.ModuleList()
        
        if n_layers == 1:
            self.layers.append(HGTEdgeLayer(in_dim, out_dim, nodes, edges, n_heads, use_norm = use_norm))
        else:
            self.layers.append(HGTEdgeLayer(in_dim, hid_dim, nodes, edges, n_heads, use_norm = use_norm))
            for _ in range(n_layers - 2):
                self.layers.append(HGTEdgeLayer(self.res_dim, hid_dim, nodes, edges, n_heads, use_norm = use_norm))
            self.layers.append(HGTEdgeLayer(self.res_dim, out_dim, nodes, edges, n_heads, use_norm = use_norm))

    def forward(self, G, node_dict, edge_dict=None, output_node=None):
        edge_dict = {} if edge_dict is None else edge_dict
        nf = node_dict
        ef = edge_dict
        for i, layer in enumerate(self.layers):
            nf, ef = layer(G, nf, ef)
            
            if i < len(self.layers) - 1:
                for key in nf:
                    nf[key] = torch.cat((nf[key], node_dict[key]), dim=1)
                for key in ef:
                    original_edge = edge_dict[key]
                    if original_edge.numel() == 0:
                        original_edge = original_edge.reshape(0, self.in_dim[key])
                    ef[key] = torch.cat((ef[key], original_edge), dim=1)
        return nf, ef
    
    def __repr__(self):
        return '{}(n_inp={}, n_hid={}, n_out={}, n_layers={})'.format(
            self.__class__.__name__, self.in_dim, self.hid_dim,
            self.out_dim, self.n_layers)
