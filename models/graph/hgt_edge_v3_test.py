"""Run with: python -m unittest -v test_hgt_edge_fixed.py"""

import unittest

import dgl
import torch

from hgt_edge_v3 import HGTEdge, HGTEdgeLayer, head_softmax_with_dummy


torch.set_num_threads(1)


class DummyHeadSoftmaxTests(unittest.TestCase):
    def test_matches_explicit_dummy_softmax_across_heads_per_edge(self):
        scores = torch.tensor([[2., -1.], [-3., 4.], [1., 3.]], dtype=torch.double)
        real, null = head_softmax_with_dummy(scores, .5)
        for edge in range(3):
            expected = torch.cat([scores[edge], scores.new_tensor([.5])]).softmax(0)
            torch.testing.assert_close(real[edge], expected[:-1])
            torch.testing.assert_close(null[edge], expected[-1])
        # Edges do not compete with one another.
        single, _ = head_softmax_with_dummy(scores[:1], .5)
        torch.testing.assert_close(single, real[:1])

    def test_dummy_suppresses_even_a_single_real_edge(self):
        real, null = head_softmax_with_dummy(torch.full((1, 3), -40.))
        self.assertLess(real.max().item(), 1e-15)
        torch.testing.assert_close(null, torch.ones(1))

    def test_extreme_scores_and_empty_graph_remain_finite(self):
        real, null = head_softmax_with_dummy(torch.tensor([[1e4, -1e4], [-1e4, -1e4]]))
        self.assertTrue(torch.isfinite(real).all())
        self.assertTrue(torch.isfinite(null).all())
        torch.testing.assert_close(real.sum(-1) + null, torch.ones(2))
        self.assertEqual(null[1].item(), 1.)
        real, null = head_softmax_with_dummy(torch.empty(0, 2))
        self.assertEqual(real.shape, (0, 2))
        self.assertEqual(null.shape, (0,))

    def test_gradients_for_real_logits_with_fixed_dummy(self):
        torch.manual_seed(11)
        scores = torch.randn(4, 2, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda s: head_softmax_with_dummy(s, 0.), (scores,)
        ))

    def test_a_single_head_is_sigmoid_not_always_one(self):
        scores = torch.tensor([[-2.], [0.], [2.]])
        real, _ = head_softmax_with_dummy(scores)
        torch.testing.assert_close(real, scores.sigmoid())


class LayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.r = ('a', 'works', 'b')
        self.s = ('c', 'helps', 'b')
        self.t = ('b', 'returns', 'a')
        self.z = ('c', 'empty', 'b')
        self.edges = [self.r, self.s, self.t, self.z]
        self.nodes = ['a', 'b', 'c']
        self.g = dgl.heterograph({
            self.r: ([0, 1, 0], [0, 0, 1]),
            self.s: ([0, 0], [0, 1]),
            self.t: ([0, 1], [0, 1]),
            self.z: ([], []),
        }, num_nodes_dict={'a': 2, 'b': 3, 'c': 1})
        self.ins = {'a': 3, 'b': 5, 'c': 2, 'works': 4, 'empty': 6}
        self.outs = {'a': 7, 'b': 4, 'c': 3, 'works': 2, 'empty': 5}
        self.x = {node: torch.randn(self.g.num_nodes(node), self.ins[node], requires_grad=True)
                  for node in self.nodes}
        self.e = {'works': torch.randn(3, 4, requires_grad=True), 'empty': torch.empty(0, 6)}

    def layer(self, edges=None, use_norm=False):
        return HGTEdgeLayer(self.ins, self.outs, self.nodes,
                            self.edges if edges is None else edges, 3,
                            dropout=0, use_norm=use_norm)

    def test_unequal_dimensions_optional_features_and_backward(self):
        layer = self.layer()
        nodes, edges, attention = layer(self.g, self.x, self.e, return_attention=True)
        for node in self.nodes:
            self.assertEqual(nodes[node].shape, (self.g.num_nodes(node), self.outs[node]))
        self.assertEqual(edges['works'].shape, (3, 2))
        self.assertEqual(edges['empty'].shape, (0, 5))
        self.assertNotIn('helps', edges)
        self.assertIsNone(attention[self.s]['edge'])
        for canonical, trace in attention.items():
            for branch in ('node', 'edge'):
                if trace[branch] is None:
                    continue
                total = trace[branch].sum(-1) + trace['null_' + branch]
                torch.testing.assert_close(total, torch.ones_like(total))
        loss = sum(value.square().sum() for value in nodes.values())
        loss = loss + sum(value.square().sum() for value in edges.values())
        loss.backward()
        for value in (*self.x.values(), self.e['works']):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
        for branch in (layer.k_linears, layer.e_linears):
            gradient = branch[layer.relation_key[self.r]].weight.grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertFalse(any('dummy' in name or 'null' in name for name, _ in layer.named_parameters()))

    def test_missing_none_and_zero_width_features_skip_only_edge_stream(self):
        layer = self.layer()
        baseline_nodes, baseline_edges = layer(self.g, self.x)
        self.assertEqual(baseline_edges, {})
        self.assertGreater(baseline_nodes['b'].abs().sum().item(), 0)
        for features in ({}, {'works': None}, {'works': torch.empty(3, 0)}):
            nodes, edges, trace = layer(self.g, self.x, features, return_attention=True)
            self.assertEqual(edges, {})
            self.assertIsNone(trace[self.r]['edge'])
            for node in self.nodes:
                torch.testing.assert_close(nodes[node], baseline_nodes[node])

    def test_relation_order_cannot_select_last_projection(self):
        first = self.layer()
        second = self.layer(edges=list(reversed(self.edges)))
        second.load_state_dict(first.state_dict())
        n1, e1 = first(self.g, self.x, self.e)
        n2, e2 = second(self.g, self.x, self.e)
        for node in n1:
            torch.testing.assert_close(n1[node], n2[node])
        for edge in e1:
            torch.testing.assert_close(e1[edge], e2[edge])

    def test_graph_features_are_unchanged_and_repeated_backward_works(self):
        self.g.nodes['b'].data['_q'] = torch.randn(3, 2)
        self.g.nodes['b'].data['_hgt_aggregate'] = torch.randn(3, 7)
        self.g.edges[self.r].data['_hgt_message'] = torch.randn(3, 9)
        node_before = {n: dict(self.g.nodes[n].data) for n in self.g.ntypes}
        edge_before = {r: dict(self.g.edges[r].data) for r in self.g.canonical_etypes}
        layer = self.layer()
        for _ in range(2):
            nodes, edges = layer(self.g, self.x, self.e)
            (sum(t.sum() for t in nodes.values()) + sum(t.sum() for t in edges.values())).backward()
        for node, values in node_before.items():
            self.assertEqual(set(self.g.nodes[node].data), set(values))
            for name, tensor in values.items():
                self.assertIs(self.g.nodes[node].data[name], tensor)
        for relation, values in edge_before.items():
            self.assertEqual(set(self.g.edges[relation].data), set(values))
            for name, tensor in values.items():
                self.assertIs(self.g.edges[relation].data[name], tensor)

    def test_batched_graph_matches_independent_graphs(self):
        layer = self.layer()
        nodes, edges = layer(self.g, self.x, self.e)
        graph = dgl.batch([self.g, self.g])
        batched_nodes, batched_edges = layer(
            graph, {k: torch.cat([v, v]) for k, v in self.x.items()},
            {k: torch.cat([v, v]) for k, v in self.e.items()},
        )
        for key in nodes:
            torch.testing.assert_close(batched_nodes[key], torch.cat([nodes[key], nodes[key]]))
        for key in edges:
            torch.testing.assert_close(batched_edges[key], torch.cat([edges[key], edges[key]]))

    def test_stacked_layers_use_updated_edge_widths(self):
        hidden = {'a': 4, 'b': 7, 'c': 3, 'works': 5, 'empty': 2}
        model = HGTEdge(self.nodes, self.edges, self.ins, hidden, self.outs, 3, 2,
                        use_norm=True, dropout=0)
        nodes, edges, trace = model(self.g, self.x, self.e, 'b', return_attention=True)
        self.assertEqual(len(trace), 3)
        self.assertEqual(nodes['b'].shape, (3, 4))
        self.assertEqual(edges['works'].shape, (3, 2))
        self.assertIsNone(trace[2][self.s]['edge'])
        sum(t.square().sum() for t in (*nodes.values(), *edges.values())).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertIn('n_layers=3', repr(model))
        self.assertIn('num_relations=4', repr(model.layers[0]))

    def test_duplicate_relation_names_use_canonical_parameters_and_features(self):
        left, right = ('a', 'r', 'b'), ('c', 'r', 'b')
        graph = dgl.heterograph({left: ([0], [0]), right: ([0], [0])})
        model = HGTEdgeLayer({'a': 2, 'b': 3, 'c': 4, left: 1, right: 5},
                             {'a': 3, 'b': 2, 'c': 1, left: 4, right: 6},
                             ['a', 'b', 'c'], [left, right], 2, dropout=0)
        x = {'a': torch.randn(1, 2), 'b': torch.randn(1, 3), 'c': torch.randn(1, 4)}
        _, edges = model(graph, x, {left: torch.randn(1, 1), right: torch.randn(1, 5)})
        self.assertEqual(edges[left].shape, (1, 4))
        self.assertEqual(edges[right].shape, (1, 6))
        self.assertNotEqual(model.relation_key[left], model.relation_key[right])
        with self.assertRaisesRegex(ValueError, 'canonical'):
            model(graph, x, {'r': torch.randn(1, 1)})

    def test_all_empty_relations_and_zero_node_type(self):
        relation = ('a', 'r', 'b')
        graph = dgl.heterograph({relation: ([], [])}, num_nodes_dict={'a': 0, 'b': 2})
        layer = HGTEdgeLayer({'a': 2, 'b': 3}, {'a': 3, 'b': 2}, ['a', 'b'], [relation], 2,
                            dropout=0)
        nodes, edges, trace = layer(graph, {'a': torch.empty(0, 2), 'b': torch.randn(2, 3)},
                                     return_attention=True)
        self.assertEqual(nodes['a'].shape, (0, 3))
        torch.testing.assert_close(nodes['b'], torch.zeros(2, 2))
        self.assertEqual(trace[relation]['null_node'].shape, (0,))
        self.assertEqual(edges, {})

    def test_cpu_autocast(self):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            nodes, edges = self.layer()(self.g, self.x, self.e)
        self.assertTrue(all(torch.isfinite(t).all() for t in (*nodes.values(), *edges.values())))


class ExactBehaviorTests(unittest.TestCase):
    @staticmethod
    def scalar_layer(relations, with_edge=False):
        inputs = {'a': 1, 'b': 1}
        outputs = {'a': 1, 'b': 1}
        if with_edge:
            inputs['r'] = outputs['r'] = 1
        layer = HGTEdgeLayer(inputs, outputs, ['a', 'b'], relations, 1, dropout=0,
                            message_weighting='dummy')
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.fill_(1)
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear):
                    if module.bias is not None:
                        module.bias.zero_()
            for key in layer.q_linears:
                layer.q_linears[key].weight.zero_()
        return layer

    def test_mean_includes_both_relations_and_both_receive_gradients(self):
        r, s = ('a', 'r', 'b'), ('a', 's', 'b')
        graph = dgl.heterograph({r: ([0], [0]), s: ([1], [0])}, num_nodes_dict={'a': 2, 'b': 1})
        layer = self.scalar_layer([r, s])
        nodes, _ = layer(graph, {'a': torch.tensor([[2.], [6.]]), 'b': torch.ones(1, 1)})
        # Each edge's single head gets 1/2; relation messages are 1 and 3.
        torch.testing.assert_close(nodes['b'], torch.tensor([[2.]]))
        nodes['b'].sum().backward()
        for relation, expected in ((r, .5), (s, 1.5)):
            gradient = layer.v_linears[layer.relation_key[relation]].weight.grad
            torch.testing.assert_close(gradient, torch.tensor([[expected]]))

    def test_split_node_and_edge_streams_are_normalized_separately(self):
        r = ('a', 'r', 'b')
        graph = dgl.heterograph({r: ([0], [0])})
        layer = self.scalar_layer([r], with_edge=True)
        with torch.no_grad():
            layer.q_linears[layer.relation_key[r]].weight.fill_(1)
        nodes, edges, trace = layer(graph, {'a': torch.ones(1, 1), 'b': torch.ones(1, 1)},
                                    {'r': torch.tensor([[2.]])}, return_attention=True)
        node_gate, edge_gate = torch.tensor([[1.]]).sigmoid(), torch.tensor([[2.]]).sigmoid()
        torch.testing.assert_close(nodes['b'], node_gate + 2 * edge_gate)
        torch.testing.assert_close(trace[r]['node'], node_gate)
        torch.testing.assert_close(trace[r]['edge'], edge_gate)
        torch.testing.assert_close(edges['r'], 2 * edge_gate)

    def test_both_streams_and_edge_update_can_be_suppressed(self):
        r = ('a', 'r', 'b')
        graph = dgl.heterograph({r: ([0], [0])})
        layer = self.scalar_layer([r], with_edge=True)
        key = layer.relation_key[r]
        with torch.no_grad():
            layer.q_linears[key].weight.fill_(1)
            layer.k_linears[key].weight.fill_(-40)
            layer.e_linears[key].weight.fill_(-20)
        nodes, edges = layer(graph, {'a': torch.ones(1, 1), 'b': torch.ones(1, 1)},
                              {'r': torch.tensor([[2.]])})
        self.assertLess(nodes['b'].abs().max().item(), 1e-15)
        self.assertLess(edges['r'].abs().max().item(), 1e-15)

    def test_incoming_edges_are_summed_without_neighbor_softmax(self):
        r = ('a', 'r', 'b')
        graph = dgl.heterograph({r: ([0], [0])})
        duplicate = dgl.heterograph({r: ([0, 0], [0, 0])})
        layer = self.scalar_layer([r])
        features = {'a': torch.tensor([[2.]]), 'b': torch.ones(1, 1)}
        once, _ = layer(graph, features)
        twice, _ = layer(duplicate, features)
        torch.testing.assert_close(twice['b'], 2 * once['b'])

    def test_signed_mode_preserves_negative_message_coefficients(self):
        r = ('a', 'r', 'b')
        graph = dgl.heterograph({r: ([0], [0])})
        layer = self.scalar_layer([r])
        layer.message_weighting = 'signed'
        key = layer.relation_key[r]
        with torch.no_grad():
            layer.q_linears[key].weight.fill_(1)
            layer.k_linears[key].weight.fill_(-1)
        nodes, _, trace = layer(graph, {'a': torch.tensor([[2.]]), 'b': torch.ones(1, 1)},
                                 return_attention=True)
        torch.testing.assert_close(trace[r]['node_message'], torch.tensor([[-2.]]))
        # Signed aggregate is -2 * 2 = -4; original LeakyReLU maps it to -.04.
        torch.testing.assert_close(nodes['b'], torch.tensor([[-.04]]))

    def test_original_attention_rules_are_available_for_a_baseline(self):
        r = ('a', 'r', 'b')
        graph = dgl.heterograph({r: ([0], [0])})
        layer = self.scalar_layer([r], with_edge=True)
        layer.message_weighting = 'signed'
        layer.dummy_logit = None
        with torch.no_grad():
            layer.q_linears[layer.relation_key[r]].weight.fill_(1)
        nodes, edges, trace = layer(graph, {'a': torch.ones(1, 1), 'b': torch.ones(1, 1)},
                                    {'r': torch.tensor([[2.]])}, return_attention=True)
        # Original raw coefficients: 1 and 2; original head softmax: [1].
        torch.testing.assert_close(nodes['b'], torch.tensor([[5.]]))
        torch.testing.assert_close(edges['r'], torch.tensor([[2.]]))
        torch.testing.assert_close(trace[r]['edge'], torch.ones(1, 1))

    def test_empty_relation_counts_in_schema_mean(self):
        r, s = ('a', 'r', 'b'), ('a', 'empty', 'b')
        graph = dgl.heterograph({r: ([0], [0]), s: ([], [])})
        layer = self.scalar_layer([r, s])
        nodes, _ = layer(graph, {'a': torch.tensor([[2.]]), 'b': torch.ones(1, 1)})
        torch.testing.assert_close(nodes['b'], torch.tensor([[.5]]))


class OriginalBehaviorRegressionTests(unittest.TestCase):
    def test_default_preserves_signed_messages_when_dummy_suppresses_edge_update(self):
        relation = ('a', 'r', 'b')
        graph = dgl.heterograph({relation: ([0], [0])})
        dimensions = {'a': 1, 'b': 1, 'r': 1}
        layer = HGTEdgeLayer(dimensions, dimensions, ['a', 'b'], [relation], 1)
        key = layer.relation_key[relation]
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.fill_(1.)
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear) and module.bias is not None:
                    module.bias.zero_()
            layer.k_linears[key].weight.fill_(-40.)
            layer.e_linears[key].weight.fill_(-20.)
        nodes, edges = layer(graph, {'a': torch.ones(1, 1), 'b': torch.ones(1, 1)},
                              {'r': torch.tensor([[2.]])})
        # Node coefficients remain -40 in BOTH streams, despite the tiny gate.
        torch.testing.assert_close(nodes['b'], torch.tensor([[-1.2]]))
        self.assertLess(edges['r'].abs().max().item(), 1e-15)

    def test_default_has_no_dropout_and_no_extra_equal_width_edge_projection(self):
        relation = ('a', 'r', 'b')
        dimensions = {'a': 4, 'b': 4, 'r': 4}
        model = HGTEdge(['a', 'b'], [relation], dimensions, dimensions, dimensions, 2, 1)
        graph = dgl.heterograph({relation: ([0, 1], [0, 0])})
        x = {'a': torch.randn(2, 4), 'b': torch.randn(1, 4)}
        e = {'r': torch.randn(2, 4)}
        model.train()
        first_nodes, first_edges = model(graph, x, e)
        second_nodes, second_edges = model(graph, x, e)
        for key in first_nodes:
            torch.testing.assert_close(first_nodes[key], second_nodes[key], rtol=0, atol=0)
        torch.testing.assert_close(first_edges['r'], second_edges['r'], rtol=0, atol=0)
        for layer in model.layers:
            self.assertEqual(layer.dropout.p, 0.)
            self.assertIsInstance(layer.ea_linears[layer.relation_key[relation]], torch.nn.Identity)

    def test_relation_initialization_matches_original_scale(self):
        torch.manual_seed(119)
        width = 128
        relation = ('a', 'r', 'b')
        dimensions = {'a': width, 'b': width, 'r': width}
        for heads in (1, 3):
            layer = HGTEdgeLayer(dimensions, dimensions, ['a', 'b'], [relation], heads)
            key = layer.relation_key[relation]
            # Original Xavier initialization on shape (1, H, D, D).
            expected_std = (2. / ((heads + 1) * width * width)) ** .5
            for matrices in (layer.relation_att, layer.relation_msg,
                             layer.relation_edge, layer.relation_edge_msg):
                self.assertAlmostEqual(matrices[key].detach().std().item() / expected_std,
                                       1., delta=.04)

    def test_single_head_baseline_matches_original_equations_and_gradients(self):
        torch.manual_seed(97)
        relations = [('a', 'r', 'b'), ('c', 's', 'b')]
        graph = dgl.heterograph({relations[0]: ([0, 1, 0], [0, 0, 1]),
                                relations[1]: ([0, 1], [0, 1])})
        inputs = {'a': 3, 'b': 5, 'c': 2, 'r': 2, 's': 3}
        width = 4
        outputs = {name: width for name in inputs}
        layer = HGTEdgeLayer(inputs, outputs, ['a', 'b', 'c'], relations, 1,
                             dummy_logit=None).double()
        x = {node: torch.randn(graph.num_nodes(node), inputs[node], dtype=torch.double,
                               requires_grad=True) for node in ('a', 'b', 'c')}
        features = {name: torch.randn(graph.num_edges(name), inputs[name],
                                     dtype=torch.double, requires_grad=True) for name in ('r', 's')}
        actual_nodes, actual_edges = layer(graph, x, features)
        relation_messages, expected_edges = [], {}
        for relation in relations:
            source, name, target = relation
            key = layer.relation_key[relation]
            source_ids, destination_ids = graph.edges(etype=relation)
            query = layer.q_linears[key](x[target])[destination_ids]
            source_key = layer.k_linears[key](x[source])[source_ids] @ layer.relation_att[key][0]
            source_value = layer.v_linears[key](x[source])[source_ids] @ layer.relation_msg[key][0]
            edge_key = layer.e_linears[key](features[name]) @ layer.relation_edge[key][0]
            edge_value = layer.ev_linears[key](features[name]) @ layer.relation_edge_msg[key][0]
            node_score = (query * source_key).sum(-1, keepdim=True)
            edge_score = (query * edge_key).sum(-1, keepdim=True)
            node_score = node_score * layer.relation_pri[key][0] / width ** .5
            edge_score = edge_score * layer.relation_pri[key][0] / width ** .5
            messages = node_score * source_value + edge_score * edge_value
            reduced = messages.new_zeros(graph.num_nodes(target), width).index_add(
                0, destination_ids, messages)
            relation_messages.append(reduced)
            # Original ordinary softmax with one head is identically 1.
            expected_edges[name] = torch.nn.functional.leaky_relu(edge_value)
        mean = torch.stack(relation_messages).mean(0)
        expected_node = torch.nn.functional.leaky_relu(layer.a_linears[layer.node_key['b']](mean))
        torch.testing.assert_close(actual_nodes['b'], expected_node)
        for name in expected_edges:
            torch.testing.assert_close(actual_edges[name], expected_edges[name])
        actual_loss = actual_nodes['b'].square().sum() + sum(t.square().sum() for t in actual_edges.values())
        expected_loss = expected_node.square().sum() + sum(t.square().sum() for t in expected_edges.values())
        differentiated = tuple(layer.parameters()) + tuple(x.values()) + tuple(features.values())
        actual_grads = torch.autograd.grad(actual_loss, differentiated, allow_unused=True)
        expected_grads = torch.autograd.grad(expected_loss, differentiated, allow_unused=True)
        for actual, expected in zip(actual_grads, expected_grads):
            if actual is None or expected is None:
                self.assertIs(actual, expected)
            else:
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)


if __name__ == '__main__':
    unittest.main()
