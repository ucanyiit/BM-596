import type { DocumentDetail, ResultItem } from "../types";
import { formatScore } from "../utils/formatters";
import { ModalShell } from "./ModalShell";

export type SelectedResult = {
  item: ResultItem;
  source: string;
};

type DocumentModalProps = {
  selected: SelectedResult | null;
  onClose: () => void;
};

function detailFromResult(item: ResultItem): DocumentDetail {
  return {
    docno: item.docno,
    title: item.title || item.docno,
    head: item.head ?? "",
    text: item.text ?? "",
  };
}

export function DocumentModal({ selected, onClose }: DocumentModalProps) {
  if (!selected) {
    return null;
  }

  const { item, source } = selected;
  const detail = detailFromResult(item);
  const displayTitle = detail.title || item.docno;

  return (
    <ModalShell
      open
      onClose={onClose}
      subtitle={`${source} · Rank #${item.rank}`}
      title={displayTitle}
      boxClassName="flex max-h-[85vh] max-w-3xl flex-col gap-4"
    >
      <dl className="grid grid-cols-2 gap-2 text-sm">
        <div>
          <dt className="font-semibold opacity-70">Document ID</dt>
          <dd className="font-mono">{item.docno}</dd>
        </div>
        <div>
          <dt className="font-semibold opacity-70">Score</dt>
          <dd className="tabular-nums">{formatScore(item.score)}</dd>
        </div>
      </dl>

      {item.summary ? (
        <section className="text-sm">
          <h4 className="mb-2 font-semibold uppercase tracking-wide opacity-70">
            Summary
          </h4>
          <p className="line-clamp-4">{item.summary}</p>
        </section>
      ) : null}

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto text-sm">
        {detail.head ? (
          <section>
            <p className="whitespace-pre-wrap">{detail.head}</p>
          </section>
        ) : null}
        <section>
          <h4 className="mb-2 font-semibold uppercase tracking-wide opacity-70">
            Text
          </h4>
          <p className="whitespace-pre-wrap">
            {detail.text || "No body text available."}
          </p>
        </section>
      </div>
    </ModalShell>
  );
}
