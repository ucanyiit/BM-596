import { useMemo } from "react";

import type { ReformulatedQueries } from "../types";
import { llmColumnLabel } from "../utils/formatters";
import { ModalShell } from "./ModalShell";

type ReformulatedRow = {
  id: string;
  method: string;
  query: string;
};

function buildRows(queries: ReformulatedQueries): ReformulatedRow[] {
  const rows: ReformulatedRow[] = [];

  if (queries.bm25) {
    rows.push({
      id: "bm25",
      method: "BM25 (original)",
      query: queries.bm25,
    });
  }
  if (queries.rocchio) {
    rows.push({
      id: "rocchio",
      method: "Rocchio",
      query: queries.rocchio,
    });
  }
  for (const [model, value] of Object.entries(queries.llm)) {
    if (value) {
      rows.push({
        id: model,
        method: llmColumnLabel(model),
        query: value,
      });
    }
  }

  return rows;
}

function ReformulatedQueriesTable({ rows }: { rows: ReformulatedRow[] }) {
  return (
    <div className="mt-2 overflow-x-auto">
      <table className="table table-sm w-full text-left">
        <thead>
          <tr>
            <th className="w-40 shrink-0">Method</th>
            <th>Query</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id} className="align-top">
              <td className="font-medium whitespace-nowrap">{row.method}</td>
              <td className="font-mono text-sm break-words whitespace-pre-wrap">
                {row.query}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

type ReformulatedQueriesModalProps = {
  open: boolean;
  onClose: () => void;
  queries: ReformulatedQueries | null;
  queryHeading: string;
};

export function ReformulatedQueriesModal({
  open,
  onClose,
  queries,
  queryHeading,
}: ReformulatedQueriesModalProps) {
  const rows = useMemo(() => (queries ? buildRows(queries) : []), [queries]);

  if (!open || !queries || rows.length === 0) {
    return null;
  }

  return (
    <ModalShell
      open={open}
      onClose={onClose}
      subtitle="Reformulated queries"
      title={queryHeading || "Query"}
      boxClassName="flex max-h-[85vh] max-w-3xl flex-col"
    >
      <div className="min-h-0 flex-1 overflow-y-auto">
        <ReformulatedQueriesTable rows={rows} />
      </div>
    </ModalShell>
  );
}

export function hasReformulatedQueries(
  queries: ReformulatedQueries | null,
): boolean {
  if (!queries) {
    return false;
  }
  const hasLlm = Object.values(queries.llm).some(Boolean);
  return Boolean(queries.rocchio || hasLlm);
}
