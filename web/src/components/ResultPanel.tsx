import { Fragment, useMemo, useState } from "react";

import type { ResultItem, SearchResponse } from "../types";
import { formatScore, llmColumnLabel } from "../utils/formatters";
import {
  buildLlmRunsForPanel,
  buildReformulatedQueries,
  type LlmRunView,
} from "../utils/searchView";
import { DocumentModal, type SelectedResult } from "./DocumentModal";
import { ModalShell } from "./ModalShell";
import {
  hasReformulatedQueries,
  ReformulatedQueriesModal,
} from "./ReformulatedQueriesModal";

export type { LlmRunView };

type ResultPanelProps = {
  title?: string;
  queryHeading: string;
  topicId: string | null;
  loading: boolean;
  skeletonRows: number;
  relevantDocnos?: Set<string>;
  results: SearchResponse | null;
  requestedLlmModels: string[];
};

type ComparisonRow = {
  bm25?: ResultItem;
  rocchio?: ResultItem;
  llms: Record<string, ResultItem | undefined>;
  rank: number;
};

function formatDurationMs(durationMs: number | null): string {
  if (durationMs == null) {
    return "—";
  }
  if (durationMs > 2000) {
    return `${(durationMs / 1000).toFixed(2)} s`;
  }
  return `${durationMs.toFixed(2)} ms`;
}

type RunMetricRow = {
  id: string;
  label: string;
  durationMs: number | null;
  results: ResultItem[];
};

function RunMetricsTable({
  rows,
  showRelevant,
  relevantDocnos,
}: {
  rows: RunMetricRow[];
  showRelevant: boolean;
  relevantDocnos?: Set<string>;
}) {
  return (
    <table className="table table-sm w-full text-left">
      <thead>
        <tr>
          <th>Method</th>
          <th className="text-right">Time</th>
          {showRelevant ? <th className="text-right">Relevant</th> : null}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.id}>
            <td>{row.label}</td>
            <td className="text-right tabular-nums">
              {formatDurationMs(row.durationMs)}
            </td>
            {showRelevant ? (
              <td className="text-right tabular-nums">
                {countRelevant(row.results, relevantDocnos)}/
                {row.results.length}
              </td>
            ) : null}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function RunMetricsModal({
  open,
  onClose,
  rows,
  showRelevant,
  relevantDocnos,
  resultCount,
  topicId,
}: {
  open: boolean;
  onClose: () => void;
  rows: RunMetricRow[];
  showRelevant: boolean;
  relevantDocnos?: Set<string>;
  resultCount: number;
  topicId: string | null;
}) {
  return (
    <ModalShell
      open={open}
      onClose={onClose}
      subtitle="Run metrics"
      title={`${resultCount} results`}
    >
      <RunMetricsTable
        rows={rows}
        showRelevant={showRelevant}
        relevantDocnos={relevantDocnos}
      />

      {showRelevant && topicId ? (
        <p className="mt-3 text-xs opacity-70">
          Relevant counts use AP qrels for topic {topicId}.
        </p>
      ) : null}
    </ModalShell>
  );
}

function comparisonColGroup(methodCount: number) {
  const titleColWidth = `calc((100% - 3.5rem) / ${methodCount} - 5rem)`;
  const cols = [<col key="rank" className="w-14" />];
  for (let index = 0; index < methodCount; index += 1) {
    cols.push(
      <col key={`title-${index}`} style={{ width: titleColWidth }} />,
      <col key={`score-${index}`} className="w-20" />,
    );
  }
  return <colgroup>{cols}</colgroup>;
}

function isRelevant(docno: string, relevantDocnos?: Set<string>): boolean {
  return relevantDocnos?.has(docno) ?? false;
}

function countRelevant(
  results: ResultItem[],
  relevantDocnos?: Set<string>,
): number {
  if (!relevantDocnos) {
    return 0;
  }
  return results.filter((item) => relevantDocnos.has(item.docno)).length;
}

function relevantCellClass(relevant: boolean): string {
  return relevant ? "border-success !bg-success/15" : "";
}

function buildRows(
  bm25Results: ResultItem[],
  rocchioResults: ResultItem[],
  llmRuns: LlmRunView[],
): ComparisonRow[] {
  const lengths = [
    bm25Results.length,
    rocchioResults.length,
    ...llmRuns.map((run) => run.results.length),
  ];
  const rowCount = Math.max(0, ...lengths);

  return Array.from({ length: rowCount }, (_, index) => {
    const llms: Record<string, ResultItem | undefined> = {};
    for (const run of llmRuns) {
      llms[run.model] = run.results[index];
    }
    return {
      bm25: bm25Results[index],
      rocchio: rocchioResults[index],
      llms,
      rank: index + 1,
    };
  });
}

function rowHasResults(row: ComparisonRow, llmModels: string[]): boolean {
  if (row.bm25 || row.rocchio) {
    return true;
  }
  return llmModels.some((model) => row.llms[model]);
}

function ResultTitle({
  item,
  relevant,
  onSelect,
}: {
  item: ResultItem;
  relevant: boolean;
  onSelect: (item: ResultItem) => void;
}) {
  const label = item.title || item.docno;
  const summary = item.summary || "No summary available.";

  return (
    <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
      <button
        type="button"
        className="link link-primary max-w-full text-left font-medium line-clamp-2 break-words"
        title={summary}
        onClick={() => onSelect(item)}
      >
        {label}
      </button>
    </div>
  );
}

function ComparisonTable({
  rows,
  relevantDocnos,
  llmRuns,
  onSelect,
}: {
  rows: ComparisonRow[];
  relevantDocnos?: Set<string>;
  llmRuns: LlmRunView[];
  onSelect: (item: ResultItem, source: string) => void;
}) {
  const methodCount = 2 + llmRuns.length;

  const renderMethodGroup = (item: ResultItem | undefined, source: string) => {
    if (!item) {
      return (
        <>
          <td className="border-l-8">
            <span className="opacity-50">—</span>
          </td>
          <td className="text-right tabular-nums">
            <span className="opacity-50">—</span>
          </td>
        </>
      );
    }

    const relevant = isRelevant(item.docno, relevantDocnos);
    const cellClass = relevantCellClass(relevant);

    return (
      <>
        <td className={`min-w-0 ${cellClass} border-l-8`}>
          <ResultTitle
            item={item}
            relevant={relevant}
            onSelect={(selected) => onSelect(selected, source)}
          />
        </td>
        <td className={`text-right tabular-nums ${cellClass}`}>
          {formatScore(item.score)}
        </td>
      </>
    );
  };

  return (
    <div className="overflow-x-auto">
      <table className="table table-zebra table-sm table-fixed w-full">
        {comparisonColGroup(methodCount)}
        <thead>
          <tr>
            <th className="sticky left-0 z-10 bg-base-100">Rank</th>
            <th className="min-w-0">BM25</th>
            <th className="text-right">Score</th>
            <th className="min-w-0">Rocchio</th>
            <th className="text-right">Score</th>
            {llmRuns.map((run) => (
              <Fragment key={run.model}>
                <th className="min-w-0">{llmColumnLabel(run.model)}</th>
                <th className="text-right">Score</th>
              </Fragment>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.rank}>
              <td className="sticky left-0 z-10 bg-base-100 font-medium">
                #{row.rank}
              </td>
              {renderMethodGroup(row.bm25, "BM25")}
              {renderMethodGroup(row.rocchio, "Rocchio")}
              {llmRuns.map((run) => (
                <Fragment key={run.model}>
                  {renderMethodGroup(
                    row.llms[run.model],
                    llmColumnLabel(run.model),
                  )}
                </Fragment>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LoadingSkeleton({
  rows,
  llmRuns,
}: {
  rows: number;
  llmRuns: LlmRunView[];
}) {
  const placeholders = Array.from({ length: rows }, (_, index) => index + 1);
  const methodCount = 2 + llmRuns.length;

  return (
    <div className="mt-4 space-y-3">
      <div className="overflow-x-auto">
        <table className="table table-sm table-fixed w-full">
          {comparisonColGroup(methodCount)}
          <thead>
            <tr>
              <th>Rank</th>
              <th className="min-w-0">BM25</th>
              <th />
              <th className="min-w-0">Rocchio</th>
              <th />
              {llmRuns.map((run) => (
                <Fragment key={run.model}>
                  <th className="min-w-0">{llmColumnLabel(run.model)}</th>
                  <th />
                </Fragment>
              ))}
            </tr>
          </thead>
          <tbody>
            {placeholders.map((rank) => (
              <tr key={rank}>
                <td>
                  <div className="skeleton h-4 w-8" />
                </td>
                <td colSpan={2}>
                  <div className="skeleton h-4 w-full max-w-xs" />
                </td>
                <td colSpan={2}>
                  <div className="skeleton h-4 w-full max-w-xs" />
                </td>
                {llmRuns.map((run) => (
                  <td key={run.model} colSpan={2}>
                    <div className="skeleton h-4 w-full max-w-xs" />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function QrelsLegend({ topicId }: { topicId: string }) {
  return (
    <p className="mt-3 flex items-center gap-2 text-sm opacity-70">
      <span
        className="inline-block h-3 w-3 shrink-0 rounded-sm border-l-4 border-success bg-success/15"
        aria-hidden
      />
      Green highlight = judged relevant for topic {topicId} (AP qrels).
    </p>
  );
}

export function ResultPanel({
  title = "Search results",
  queryHeading,
  topicId,
  loading,
  skeletonRows,
  relevantDocnos,
  results,
  requestedLlmModels,
}: ResultPanelProps) {
  const [selected, setSelected] = useState<SelectedResult | null>(null);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [reformulationsOpen, setReformulationsOpen] = useState(false);

  const bm25Results = results?.bm25?.results ?? [];
  const rocchioResults = results?.rocchio?.results ?? [];
  const bm25DurationMs = results?.bm25?.duration_ms ?? null;
  const rocchioDurationMs = results?.rocchio?.duration_ms ?? null;

  const reformulatedQueries = buildReformulatedQueries(
    results,
    queryHeading,
    requestedLlmModels,
  );
  const llmRuns = useMemo(
    () => buildLlmRunsForPanel(results, requestedLlmModels, loading),
    [loading, requestedLlmModels, results],
  );

  const showQrels = Boolean(relevantDocnos?.size && topicId);
  const llmModels = llmRuns.map((run) => run.model);

  const rows = useMemo(
    () => buildRows(bm25Results, rocchioResults, llmRuns),
    [bm25Results, llmRuns, rocchioResults],
  );

  const hasResults = rows.some((row) => rowHasResults(row, llmModels));
  const resultCount = rows.filter((row) =>
    rowHasResults(row, llmModels),
  ).length;

  const handleSelect = (item: ResultItem, source: string) => {
    setSelected({ item, source });
  };

  const showReformulations = hasReformulatedQueries(reformulatedQueries);

  const metricRows = useMemo<RunMetricRow[]>(
    () => [
      {
        id: "bm25",
        label: "BM25",
        durationMs: bm25DurationMs,
        results: bm25Results,
      },
      {
        id: "rocchio",
        label: "Rocchio",
        durationMs: rocchioDurationMs,
        results: rocchioResults,
      },
      ...llmRuns.map((run) => ({
        id: run.model,
        label: llmColumnLabel(run.model),
        durationMs: run.durationMs,
        results: run.results,
      })),
    ],
    [bm25DurationMs, bm25Results, llmRuns, rocchioDurationMs, rocchioResults],
  );

  return (
    <>
      <section className="w-full rounded-box border border-base-300 bg-base-100 p-5 shadow-sm">
        <div className="flex w-full flex-wrap items-start justify-between gap-3 pb-3">
          <div className="min-w-0 flex-1">
            <p className="text-xs font-semibold uppercase tracking-widest opacity-70">
              {title}
            </p>
            <h2 className="text-lg font-semibold break-words">
              {queryHeading || "No query selected"}
            </h2>
          </div>
          <div className="text-right text-sm opacity-70">
            {loading ? (
              <div className="max-w-xs space-y-1">
                <div className="flex items-center justify-end gap-2">
                  <span className="loading loading-spinner loading-sm" />
                  Searching…
                </div>
                {llmRuns.length > 0 ? (
                  <p className="text-xs leading-snug">
                    BM25 · Rocchio
                    {llmRuns.map((run) => (
                      <span key={run.model}>
                        {" "}
                        · {llmColumnLabel(run.model)}
                      </span>
                    ))}
                  </p>
                ) : null}
              </div>
            ) : (
              <p className="text-sm">
                <button
                  type="button"
                  className="link link-hover"
                  onClick={() => setMetricsOpen(true)}
                >
                  {resultCount} results · metrics
                </button>
                {showReformulations ? (
                  <>
                    {" · "}
                    <button
                      type="button"
                      className="link link-hover"
                      onClick={() => setReformulationsOpen(true)}
                    >
                      reformulations
                    </button>
                  </>
                ) : null}
              </p>
            )}
          </div>
        </div>

        {loading ? (
          <LoadingSkeleton rows={skeletonRows} llmRuns={llmRuns} />
        ) : hasResults ? (
          <>
            {showQrels && topicId ? <QrelsLegend topicId={topicId} /> : null}
            <div className="mt-4">
              <ComparisonTable
                rows={rows}
                relevantDocnos={relevantDocnos}
                llmRuns={llmRuns}
                onSelect={handleSelect}
              />
            </div>
          </>
        ) : (
          <div className="text-sm opacity-70">
            No results yet. Run a query to populate this view.
          </div>
        )}
      </section>
      <DocumentModal selected={selected} onClose={() => setSelected(null)} />
      <RunMetricsModal
        open={metricsOpen}
        onClose={() => setMetricsOpen(false)}
        rows={metricRows}
        showRelevant={Boolean(showQrels && hasResults)}
        relevantDocnos={relevantDocnos}
        resultCount={resultCount}
        topicId={topicId}
      />
      <ReformulatedQueriesModal
        open={reformulationsOpen}
        onClose={() => setReformulationsOpen(false)}
        queries={reformulatedQueries}
        queryHeading={queryHeading}
      />
    </>
  );
}
