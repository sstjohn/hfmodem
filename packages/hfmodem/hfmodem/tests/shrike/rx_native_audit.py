# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np


def auditor(report, bounds):
    def identity(node):
        return {k: node[k] for k in ('id', 'boundary', 'order', 'bit', 'sample',
                'native_start', 'reference_start', 'g_reference', 'bound', 'permitted')
                if k in node}

    def consequence(boundary, order, native, ref, parents, **details):
        parents = [p for p in parents if p is not None]
        chains = []
        for parent in parents:
            for chain in parent['ancestor_chains']:
                if chain not in chains:
                    chains.append(chain)
        permitted = bool(parents) and all(p['permitted'] for p in parents)
        node = dict(id=f"consequence:{len(report['consequences'])}", boundary=boundary,
                    order=order, native=native, reference=ref, inputs_identical=False,
                    permitted=permitted, **details)
        node['ancestor_chains'] = [chain + [identity(node)] for chain in chains]
        roots = {chain[1]['id']: chain[1] for chain in chains if len(chain) > 1}
        node['first_differing_ancestors'] = list(roots.values())
        report['consequences'].append(node)
        if boundary in report['boundaries']:
            stat = report['boundaries'][boundary]
            stat['consequences'] += 1
            stat['max_consequence_deviation'] = max(
                stat['max_consequence_deviation'], details.get('deviation', 0.))
        if not permitted:
            report['violations'].append(dict(kind='unattributed_consequence', **node))
        return node

    def check(name, gn, gr, native, ref, order, *, inputs_identical=True,
              parents=(), source=None, source_inputs_identical=False,
              gap_deviation=None, **details):
        parents = tuple(parents)
        stat = report['boundaries'][name]
        stat['decisions'] += 1
        if not (np.isfinite(gn) and np.isfinite(gr)):
            report['violations'].append(dict(kind='nonfinite_boundary', boundary=name,
                                            order=order, ancestor_chains=[]))
            return None
        deviation = max(abs(float(gn) - float(gr)),
                        0. if gap_deviation is None else float(gap_deviation))
        details.update(g_native=float(gn), g_reference=float(gr), deviation=deviation,
                       bound=bounds[name], decision_changed=native != ref)
        if parents or (not inputs_identical and not source_inputs_identical):
            stat['max_consequence_deviation'] = max(stat['max_consequence_deviation'], deviation)
            if native != ref or deviation:
                return consequence(name, order, native, ref, parents, **details)
            return None
        stat['max_deviation'] = max(stat['max_deviation'], deviation)
        if deviation > bounds[name]:
            report['violations'].append(dict(kind='bound', boundary=name, order=order,
                inputs_identical=inputs_identical, source=source,
                source_inputs_identical=source_inputs_identical,
                ancestor_chains=[[source]] if source is not None else [], **details))
        if native == ref:
            return None
        permitted = (abs(gr) <= bounds[name] and deviation <= bounds[name]
                     and (inputs_identical or (source is not None and source_inputs_identical)))
        root = dict(id=f"flip:{len(report['flips'])}", boundary=name, order=order,
                    native=native, reference=ref, inputs_identical=True,
                    input_values=('decision_inputs' if inputs_identical else 'source_audio_and_geometry'),
                    decision_inputs_identical=inputs_identical, permitted=permitted,
                    first_differing_ancestor=source, **details)
        root['ancestor_chains'] = [[source or dict(stage='decision', value='identical_inputs'),
                                    identity(root)]]
        stat['flips'] += 1
        stat['max_abs_g_ref'] = max(stat['max_abs_g_ref'], abs(float(gr)))
        report['flips'].append(root)
        if not permitted:
            report['violations'].append(dict(kind='flip', **root))
        if not inputs_identical:
            return consequence(name, order, native, ref, [root], **details)
        return root

    return check, consequence
