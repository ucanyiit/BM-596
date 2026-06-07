import type { Metadata } from "../types";

type MetadataStatsProps = {
  metadata: Metadata | undefined;
};

export function MetadataStats({ metadata }: MetadataStatsProps) {
  return (
    <section className="grid grid-cols-[1.4fr_1fr] items-center gap-4">
      <h1 className="text-4xl font-bold">BM596 Project</h1>

      <div className="flex items-stretch gap-2 justify-end">
        <div className="rounded-box border border-base-300 bg-base-100 px-3 py-2 shadow-sm flex gap-3 items-center">
          <div className="text-sm uppercase tracking-wide opacity-60">
            Documents
          </div>
          <div className="text-xl font-semibold">
            {metadata ? metadata.document_count.toLocaleString() : "—"}
          </div>
        </div>
        <div className="rounded-box border border-base-300 bg-base-100 px-3 py-2 shadow-sm flex gap-3 items-center">
          <div className="text-sm uppercase tracking-wide opacity-60">
            Topics
          </div>
          <div className="text-xl font-semibold">
            {metadata ? metadata.topics_count : "—"}
          </div>
        </div>
        <div className="rounded-box border border-base-300 bg-base-100 px-3 py-2 shadow-sm flex gap-3 items-center">
          <div className="text-sm uppercase tracking-wide opacity-60 whitespace-nowrap">
            Avg length
          </div>
          <div className="text-xl font-semibold">
            {metadata ? Math.round(metadata.average_document_length) : "—"}
          </div>
        </div>
      </div>
    </section>
  );
}
