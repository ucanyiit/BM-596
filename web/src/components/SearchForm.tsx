import type { FormEvent } from "react";

import type { Controls, Metadata, Topic } from "../types";
import type { SearchErrors } from "../utils/searchView";
import { LlmModelPicker } from "./LlmModelPicker";
import { SearchAlerts } from "./SearchAlerts";
import { TopicDetailsCollapse } from "./TopicDetailsCollapse";

type SearchFormProps = {
  topics: Topic[];
  selectedTopicId: string;
  selectedTopic: Topic | undefined;
  query: string;
  onQueryChange: (value: string) => void;
  onTopicChange: (topicId: string) => void;
  controls: Controls;
  onControlsChange: (
    updater: Controls | ((current: Controls) => Controls),
  ) => void;
  llmModels: string[];
  llmModelProviders: Record<string, string> | undefined;
  metadataLoading: boolean;
  metadataReady: boolean;
  metadata: Metadata | undefined;
  loading: boolean;
  errors: SearchErrors;
  onToggleLlmModel: (model: string, checked: boolean) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
};

export function SearchForm({
  topics,
  selectedTopicId,
  selectedTopic,
  query,
  onQueryChange,
  onTopicChange,
  controls,
  onControlsChange,
  llmModels,
  llmModelProviders,
  metadataLoading,
  metadataReady,
  metadata,
  loading,
  errors,
  onToggleLlmModel,
  onSubmit,
}: SearchFormProps) {
  return (
    <section className="rounded-box border border-base-300 bg-base-100 px-6 py-4 shadow-sm">
      <form className="min-w-0" onSubmit={onSubmit}>
        <label className="flex flex-row items-center gap-4 py-2">
          <span className="label-text w-44 shrink-0 font-medium">Topic</span>
          <select
            className="select select-bordered min-w-0 flex-1"
            value={selectedTopicId}
            onChange={(event) => onTopicChange(event.target.value)}
          >
            <option value="">Custom query</option>
            {topics.map((topic) => (
              <option key={topic.topic_id} value={topic.topic_id}>
                {topic.topic_id} · {topic.title}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-row items-start gap-4 py-2">
          <span className="label-text w-44 shrink-0 pt-3 font-medium">
            Query
          </span>
          <textarea
            className="textarea textarea-bordered min-w-0 flex-1"
            rows={4}
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            placeholder="Type a query or pick a topic title"
          />
        </label>

        {selectedTopic ? <TopicDetailsCollapse topic={selectedTopic} /> : null}

        <LlmModelPicker
          loading={metadataLoading}
          models={llmModels}
          selectedModels={controls.llmModels}
          providers={llmModelProviders}
          onToggle={onToggleLlmModel}
        />

        <div className="grid grid-cols-3 gap-4 py-2">
          <label className="flex min-w-0 items-center gap-4">
            <span className="label-text shrink-0 font-medium w-44">Top K</span>
            <input
              className="input input-bordered min-w-0 flex-1"
              type="number"
              min={1}
              max={100}
              value={controls.topK}
              onChange={(event) =>
                onControlsChange((current) => ({
                  ...current,
                  topK: Number(event.target.value),
                }))
              }
            />
          </label>

          <label className="flex min-w-0 items-center gap-4">
            <span className="label-text shrink-0 font-medium w-44">
              Feedback K
            </span>
            <input
              className="input input-bordered min-w-0 flex-1"
              type="number"
              min={1}
              max={20}
              value={controls.feedbackK}
              onChange={(event) =>
                onControlsChange((current) => ({
                  ...current,
                  feedbackK: Number(event.target.value),
                }))
              }
            />
          </label>

          <div className="flex items-center justify-end">
            <button
              className="btn btn-primary w-60"
              type="submit"
              disabled={loading || !metadataReady}
              title={
                !metadataReady ? "Waiting for index metadata…" : undefined
              }
            >
              {loading ? "Searching…" : "Run query"}
            </button>
          </div>
        </div>
      </form>

      <SearchAlerts errors={errors} metadata={metadata} />
    </section>
  );
}
