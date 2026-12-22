import React, { useEffect, useRef } from 'react';
import cytoscape, { Core, ElementDefinition } from 'cytoscape';
import type { GraphEdge, GraphNode } from '../types';

interface NetworkGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  layoutName: 'cose' | 'breadthfirst' | 'concentric';
  onSelectNode?: (node: GraphNode) => void;
  onSelectEdge?: (edge: GraphEdge) => void;
  height?: number;
}

const NODE_COLORS: Record<GraphNode['node_type'], string> = {
  account: '#1E40AF',
  customer: '#475569',
  beneficiary: '#0F766E',
  device: '#D97706',
  merchant: '#64748B',
};

const NODE_SHAPES: Record<GraphNode['node_type'], string> = {
  account: 'ellipse',
  customer: 'round-rectangle',
  beneficiary: 'diamond',
  device: 'hexagon',
  merchant: 'rectangle',
};

export const NetworkGraphCanvas: React.FC<NetworkGraphCanvasProps> = ({
  nodes,
  edges,
  layoutName,
  onSelectNode,
  onSelectEdge,
  height = 430,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const elements: ElementDefinition[] = [
      ...nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.label,
          node_type: n.node_type,
          color: n.is_new_in_window
            ? '#B91C1C'
            : n.change_score >= 1.5
              ? '#DC2626'
              : NODE_COLORS[n.node_type],
          shape: NODE_SHAPES[n.node_type],
          size: n.is_focus
            ? 42
            : n.node_type === 'account'
              ? Math.min(44, Math.max(26, 26 + n.change_score * 3.2))
              : n.node_type === 'beneficiary'
                ? 30
                : 24,
          borderColor: n.is_focus ? '#0B1220' : n.is_new_in_window ? '#FEE2E2' : '#FFFFFF',
          borderWidth: n.is_focus ? 3.5 : 2,
          raw: n,
        },
      })),
      ...edges.map((e) => ({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          label: e.tx_id ? e.label : e.relation_type.replace('_', ' '),
          evidence_type: e.evidence_type,
          lineStyle: e.evidence_type === 'inferred_association' ? 'dashed' : 'solid',
          lineColor:
            e.evidence_type === 'inferred_association'
              ? '#D97706'
              : e.is_rapid_onward
                ? '#B91C1C'
                : e.is_new_beneficiary
                  ? '#C2410C'
                  : e.relation_type === 'owns'
                    ? '#94A3B8'
                    : '#334155',
          width: e.is_rapid_onward ? 2.8 : e.evidence_type === 'inferred_association' ? 2.2 : 1.7,
          raw: e,
        },
      })),
    ];

    if (cyRef.current) {
      cyRef.current.destroy();
    }

    const cy = cytoscape({
      container: el,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)',
            shape: 'data(shape)' as cytoscape.Css.NodeShape,
            width: 'data(size)',
            height: 'data(size)',
            label: 'data(label)',
            color: '#0F172A',
            'font-size': 10,
            'font-weight': 600,
            'text-valign': 'bottom',
            'text-margin-y': 5,
            'text-background-color': '#FFFFFF',
            'text-background-opacity': 0.85,
            'text-background-padding': '2px',
            'border-color': 'data(borderColor)',
            'border-width': 'data(borderWidth)',
          },
        },
        {
          selector: 'edge',
          style: {
            'curve-style': 'bezier',
            'line-color': 'data(lineColor)',
            'line-style': 'data(lineStyle)' as cytoscape.Css.LineStyle,
            width: 'data(width)',
            'target-arrow-shape': 'triangle',
            'target-arrow-color': 'data(lineColor)',
            'arrow-scale': 0.85,
            opacity: 0.88,
          },
        },
        {
          selector: 'edge:selected, node:selected',
          style: {
            'border-color': '#2563EB',
            'border-width': 4,
            'line-color': '#2563EB',
            'target-arrow-color': '#2563EB',
            opacity: 1,
          },
        },
      ],
      layout:
        layoutName === 'cose'
          ? { name: 'cose', animate: false, padding: 34, nodeRepulsion: () => 12000, idealEdgeLength: () => 95 }
          : layoutName === 'breadthfirst'
            ? { name: 'breadthfirst', directed: true, padding: 30, spacingFactor: 1.35 }
            : { name: 'concentric', padding: 30, minNodeSpacing: 36 },
      wheelSensitivity: 0.25,
    });

    cy.on('tap', 'node', (evt) => {
      const raw = evt.target.data('raw') as GraphNode;
      if (raw && onSelectNode) onSelectNode(raw);
    });
    cy.on('tap', 'edge', (evt) => {
      const raw = evt.target.data('raw') as GraphEdge;
      if (raw && onSelectEdge) onSelectEdge(raw);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [nodes, edges, layoutName, onSelectNode, onSelectEdge]);

  return (
    <div className="relative w-full rounded-lg border border-slate-200 bg-slate-50/70" style={{ height }}>
      <div ref={containerRef} className="w-full h-full" />
      <div className="absolute bottom-2.5 left-2.5 flex flex-wrap items-center gap-2 rounded-lg bg-white/95 border border-slate-200 px-3 py-1.5 text-[11px] text-slate-600 shadow-sm">
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-red-600" /> Elevated / New
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-blue-800" /> Account
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rotate-45 bg-teal-700" /> Beneficiary
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 bg-amber-600" /> Device
        </span>
        <span className="inline-flex items-center gap-1 border-l border-slate-200 pl-2">
          <span className="inline-block w-4 border-t-2 border-red-700" /> Rapid onward
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block w-4 border-t-2 border-dashed border-amber-600" /> Inferred link
        </span>
      </div>
    </div>
  );
};
