import type { Topic } from "../types";

type TopicDetailsCollapseProps = {
  topic: Topic;
};

export function TopicDetailsCollapse({ topic }: TopicDetailsCollapseProps) {
  return (
    <div className="flex flex-row items-start gap-4 py-2">
      <span className="w-44 shrink-0" aria-hidden />
      <div className="collapse collapse-arrow min-w-0 flex-1 rounded-box border border-base-300 bg-base-200/40">
        <input type="checkbox" defaultChecked />
        <div className="collapse-title min-h-0 py-3 text-sm font-semibold">
          Topic {topic.topic_id}: {topic.title}
        </div>
        <div className="collapse-content space-y-3 text-sm">
          {topic.desc ? (
            <div>
              <p className="font-semibold opacity-70">Description</p>
              <p className="whitespace-pre-wrap break-words">{topic.desc}</p>
            </div>
          ) : null}
          {topic.narr ? (
            <div>
              <p className="font-semibold opacity-70">Narrative</p>
              <p className="whitespace-pre-wrap break-words">{topic.narr}</p>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
