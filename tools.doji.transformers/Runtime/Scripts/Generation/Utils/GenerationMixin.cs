using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using Unity.Profiling;
using Random = System.Random;

namespace Doji.AI.Transformers {

    public abstract partial class PreTrainedModel {

        /// <summary>
        /// Generates token ids that continue <paramref name="inputIds"/>, with greedy decoding or multinomial sampling,
        /// as transformers' <c>generate</c> does for one sequence.
        /// </summary>
        /// <param name="inputIds">The prompt, for example from <see cref="PreTrainedTokenizerBase.Encode"/>.</param>
        /// <param name="generationConfig">The settings. Null uses <see cref="GenerationConfig"/>. The fields that it
        /// leaves at their default value come from <see cref="GenerationConfig"/>
        /// (<see cref="Transformers.GenerationConfig.WithDefaultsFrom"/>).</param>
        /// <param name="streamer">Gets the prompt, then each new token, for example a <see cref="TextStreamer"/>.</param>
        /// <param name="random">The random numbers for sampling. Pass a seeded one for repeatable results.</param>
        /// <param name="cancellationToken">Stops generation between decoding steps or prompt chunks.</param>
        /// <param name="cache">A cache to keep between calls, from <see cref="CreateCache()"/> or
        /// <see cref="CreateStaticCache"/>. Its tokens are the start of <paramref name="inputIds"/> when it was used
        /// before; their keys and values are not computed again, only the rest of the prompt. After the call, it holds
        /// the prompt and the new tokens, except the last one. Null makes a new cache for the call.</param>
        /// <returns>The prompt followed by the new tokens.</returns>
        public Task<int[]> GenerateAsync(IReadOnlyList<int> inputIds, GenerationConfig generationConfig = null, BaseStreamer streamer = null,
            Random random = null, CancellationToken cancellationToken = default, Cache cache = null) {
            return GenerateAsync(inputIds, generationConfig, streamer, random, false, cancellationToken, cache);
        }

        /// <inheritdoc cref="GenerateAsync(IReadOnlyList{int}, GenerationConfig, BaseStreamer, Random, CancellationToken, Cache)"/>
        public int[] Generate(IReadOnlyList<int> inputIds, GenerationConfig generationConfig = null, BaseStreamer streamer = null, Random random = null,
            Cache cache = null) {
            return SyncTask.Run(GenerateAsync(inputIds, generationConfig, streamer, random, true, default, cache));
        }

        private async Task<int[]> GenerateAsync(IReadOnlyList<int> inputIds, GenerationConfig generationConfig, BaseStreamer streamer,
            Random random, bool sync, CancellationToken cancellationToken, Cache userCache) {
            if (inputIds == null || inputIds.Count == 0) {
                throw new ArgumentException("The prompt has no tokens.", nameof(inputIds));
            }
            // Like transformers: the fields that a passed config leaves at their default come from the model's config.
            var config = generationConfig?.WithDefaultsFrom(GenerationConfig) ?? GenerationConfig;
            if (config.NumBeams != 1) {
                throw new NotSupportedException("Beam search is not supported. Set `num_beams` to 1.");
            }
            random ??= new Random();
            var ids = new List<int>(inputIds);
            int maxLength = config.MaxNewTokens.HasValue ? ids.Count + config.MaxNewTokens.Value : config.MaxLength;
            LogitsProcessorList processors = GetLogitsProcessor(config, ids.Count);
            StoppingCriteriaList stoppingCriteria = GetStoppingCriteria(config, maxLength);

            if (userCache is StaticCache fixedCache && fixedCache.MaxCacheLen < maxLength - 1) {
                throw new ArgumentException($"The static cache has {fixedCache.MaxCacheLen} positions, fewer than the {maxLength - 1} that this generation needs. Create a larger cache.", nameof(userCache));
            }
            streamer?.Put(inputIds);
            if (config.PromptLookupNumTokens is int draftTokens && config.UseCache) {
                return await GenerateWithPromptLookupAsync(ids, maxLength, draftTokens, config, processors, stoppingCriteria, streamer,
                    sync, cancellationToken, userCache);
            }
            if (_worker.backendType == BackendType.GPUCompute && config.UseCache) {
                return await GenerateOnGpuAsync(ids, maxLength, config, stoppingCriteria, streamer, random, sync, cancellationToken, userCache);
            }
            var cache = userCache ?? CreateCache(config, maxLength);
            try {
                ReusePrefix(cache, ids);
                while (ids.Count < maxLength) {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (!config.UseCache || RecomputesCache(ids.Count, cache.GetSeqLength())) {
                        cache.Clear();
                    }
                    // Like prepare_inputs_for_generation: run only the tokens that are not in the cache.
                    var newIds = ids.GetRange(cache.GetSeqLength(), ids.Count - cache.GetSeqLength());
                    float[] scores = await ForwardAsync(newIds, cache, config.PrefillChunkSize, sync, cancellationToken);
                    cancellationToken.ThrowIfCancellationRequested();
                    processors.Process(ids, scores);
                    int next = config.DoSample ? Multinomial(scores, random.NextDouble()) : ArgMax(scores);
                    ids.Add(next);
                    streamer?.Put(new[] { next });
                    if (stoppingCriteria.IsDone(ids)) {
                        break;
                    }
                }
            } catch {
                userCache?.Clear();
                throw;
            } finally {
                if (userCache == null) {
                    cache.Dispose();
                } else {
                    KeepTokens(userCache, ids);
                }
                streamer?.End();
            }
            return ids.ToArray();
        }

        /// <summary>
        /// Keeps the first tokens of <paramref name="cache"/> that are also the start of <paramref name="ids"/>, and
        /// drops the rest. It leaves at least one token of <paramref name="ids"/> to run, so that the logits of the last
        /// token exist. A cache that cannot drop tokens (see <see cref="Cache.TryCrop"/>) is cleared instead.
        /// </summary>
        /// <returns>The number of tokens of <paramref name="ids"/> that the cache already holds.</returns>
        private static int ReusePrefix(Cache cache, IReadOnlyList<int> ids) {
            int length = cache.GetSeqLength();
            if (length == 0) {
                cache.Tokens.Clear();
                return 0;
            }
            if (cache.Tokens.Count != length) {
                // The tokens are not known, as after Forward: the keys and values cannot be matched to a prompt.
                cache.Clear();
                return 0;
            }
            int common = 0;
            int limit = Math.Min(length, ids.Count - 1);
            while (common < limit && cache.Tokens[common] == ids[common]) {
                common++;
            }
            if (common < length) {
                if (!cache.TryCrop(common)) {
                    cache.Clear();
                    return 0;
                }
                cache.Tokens.RemoveRange(common, length - common);
            }
            return common;
        }

        /// <summary>
        /// After a generation, records which tokens the cache holds: the first ones of <paramref name="ids"/>. Steps that
        /// ran past the last token (a stopping criterion ends the generation between steps) are dropped.
        /// </summary>
        private static void KeepTokens(Cache cache, IReadOnlyList<int> ids) {
            int length = cache.GetSeqLength();
            if (length > ids.Count) {
                if (!cache.TryCrop(ids.Count)) {
                    cache.Clear();
                    return;
                }
                length = ids.Count;
            }
            cache.Tokens.Clear();
            cache.Tokens.AddRange(ids.Take(length));
        }

        /// <summary>
        /// Greedy decoding with prompt lookup, as transformers' assisted generation with a
        /// <c>PromptLookupCandidateGenerator</c>. Each step drafts the tokens that followed the last n-gram earlier in
        /// the sequence (<see cref="PromptLookupCandidates"/>), runs the last token and the draft in one run, keeps
        /// the draft tokens that greedy decoding picks too, and adds the token that greedy decoding picks after them.
        /// The cache then drops the keys and values of the rejected draft tokens (<see cref="Cache.TryCrop"/>).
        /// </summary>
        private async Task<int[]> GenerateWithPromptLookupAsync(List<int> ids, int maxLength, int draftTokens, GenerationConfig config,
            LogitsProcessorList processors, StoppingCriteriaList stoppingCriteria, BaseStreamer streamer, bool sync,
            CancellationToken cancellationToken, Cache userCache) {
            Cache cache = null;
            try {
                if (draftTokens <= 0) {
                    throw new ArgumentOutOfRangeException(nameof(config), draftTokens, "prompt_lookup_num_tokens must be positive.");
                }
                if (config.DoSample) {
                    throw new NotSupportedException("Prompt lookup decoding supports greedy decoding only. Set `do_sample` to false.");
                }
                if (!SupportsLogitsIndices) {
                    throw new NotSupportedException($"Prompt lookup decoding needs a model with the {LogitsIndicesInput} input, as the models of FromGguf have.");
                }
                cache = userCache ?? CreateStaticCache(maxLength - 1);
                if (!cache.CanCrop) {
                    throw new NotSupportedException("Prompt lookup decoding needs a StaticCache of a model without linear attention layers.");
                }
                int ngram = config.MaxMatchingNgramSize ?? 2;
                ReusePrefix(cache, ids);
                while (ids.Count < maxLength) {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (RecomputesCache(ids.Count, cache.GetSeqLength())) {
                        cache.Clear();
                    }
                    // The tokens before the last one, as the prompt is read without a draft.
                    int past = cache.GetSeqLength();
                    if (ids.Count - 1 > past) {
                        await PrefillAsync(ids.GetRange(past, ids.Count - 1 - past), cache, config.PrefillChunkSize, sync, cancellationToken,
                            sequenceLength: ids.Count);
                    }
                    int limit = Math.Min(draftTokens, maxLength - ids.Count - 1);
                    if (RecomputeCacheAtLength is int at && ids.Count < at) {
                        // LongRoPE picks its factors from the length of the run: the draft stays in the short ones.
                        limit = Math.Min(limit, at - 1 - ids.Count);
                    }
                    var draft = PromptLookupCandidates(ids, ngram, limit);
                    var run = new int[draft.Count + 1];
                    run[0] = ids[^1];
                    draft.CopyTo(run, 1);
                    // Without logits processors, the argmax runs on the device and only the tokens are read back.
                    int[] best = processors.Count == 0 ? await ForwardArgMaxAsync(run, cache, sync) : null;
                    float[][] rows = best == null ? await ForwardAllAsync(run, cache, sync) : null;
                    cancellationToken.ThrowIfCancellationRequested();
                    bool done = false;
                    for (int j = 0; j < run.Length; j++) {
                        int next;
                        if (best != null) {
                            next = best[j];
                        } else {
                            processors.Process(ids, rows[j]);
                            next = ArgMax(rows[j]);
                        }
                        ids.Add(next);
                        streamer?.Put(new[] { next });
                        if (stoppingCriteria.IsDone(ids)) {
                            done = true;
                            break;
                        }
                        if (j == draft.Count || next != draft[j]) {
                            break;
                        }
                    }
                    // The cache holds the whole draft: keep the tokens before the last one.
                    cache.TryCrop(Math.Min(cache.GetSeqLength(), ids.Count - 1));
                    if (done) {
                        break;
                    }
                }
            } catch {
                userCache?.Clear();
                throw;
            } finally {
                if (userCache == null) {
                    cache?.Dispose();
                } else {
                    KeepTokens(userCache, ids);
                }
                streamer?.End();
            }
            return ids.ToArray();
        }

        /// <summary>
        /// The draft of prompt lookup decoding, as <c>PromptLookupCandidateGenerator.get_candidates</c> of
        /// transformers: for n-grams from <paramref name="maxNgramSize"/> tokens down to 1, the first earlier place
        /// where the last n tokens of <paramref name="ids"/> occur, and up to <paramref name="numTokens"/> tokens that
        /// follow it. Empty if there is none.
        /// </summary>
        internal static List<int> PromptLookupCandidates(IReadOnlyList<int> ids, int maxNgramSize, int numTokens) {
            var draft = new List<int>();
            if (numTokens <= 0) {
                return draft;
            }
            for (int n = Math.Min(maxNgramSize, ids.Count - 1); n > 0; n--) {
                int ngram = ids.Count - n;
                for (int i = 0; i + n < ids.Count; i++) {
                    bool match = true;
                    for (int k = 0; k < n && match; k++) {
                        match = ids[i + k] == ids[ngram + k];
                    }
                    if (!match) {
                        continue;
                    }
                    int end = Math.Min(i + n + numTokens, ids.Count);
                    for (int t = i + n; t < end; t++) {
                        draft.Add(ids[t]);
                    }
                    return draft;
                }
            }
            return draft;
        }

        /// <summary>
        /// The cache of a generation, as <c>_prepare_cache_for_generation</c> of transformers picks it from
        /// <see cref="GenerationConfig.CacheImplementation"/>: a <see cref="DynamicCache"/> by default, or a
        /// <see cref="StaticCache"/> of <c>max_length - 1</c> positions, or <see cref="GenerationConfig.MaxCacheLen"/>
        /// if that is more.
        /// </summary>
        internal Cache CreateCache(GenerationConfig config, int maxLength) {
            switch (config.CacheImplementation) {
                case null:
                case "dynamic":
                    return CreateCache();
                case "static":
                    return CreateStaticCache(Math.Max(maxLength - 1, config.MaxCacheLen ?? 0));
                default:
                    throw new NotSupportedException($"The cache_implementation '{config.CacheImplementation}' is not supported. Use \"dynamic\" or \"static\".");
            }
        }

        /// <summary>
        /// The sequence length at which generation throws the cache away and runs the model on all tokens again, or
        /// null. A model whose rotary embedding depends on the sequence length sets it.
        /// </summary>
        protected internal virtual int? RecomputeCacheAtLength => null;

        /// <summary>
        /// Whether a step on <paramref name="length"/> tokens with <paramref name="cached"/> tokens in the cache runs on
        /// all tokens again, as <c>prepare_inputs_for_generation</c> of transformers decides it.
        /// </summary>
        private bool RecomputesCache(int length, int cached) {
            return RecomputeCacheAtLength is int at && length >= at && cached > 0 && cached <= at - 1;
        }

        private GpuSampler _sampler;

        // The main-thread work of GenerateAsync in a frame, and its parts.
        private static readonly ProfilerMarker FrameMarker = new("Doji.Generate.Frame");
        private static readonly ProfilerMarker StepMarker = new("Doji.Generate.Step");
        private static readonly ProfilerMarker SampleMarker = new("Doji.Generate.Sample");
        private static readonly ProfilerMarker TokensMarker = new("Doji.Generate.Tokens");
        private GenerationPacing _pacing = new GenerationPacing();

        /// <summary>
        /// How much work <see cref="GenerateAsync(IReadOnlyList{int}, GenerationConfig, BaseStreamer, Random, CancellationToken)"/>
        /// does per frame on the GPU backend. It is read when a generation starts.
        /// </summary>
        public GenerationPacing Pacing {
            get => _pacing;
            set => _pacing = value ?? throw new ArgumentNullException(nameof(value));
        }

        /// <summary>
        /// Generates with the logits processors and the sampling on the GPU (<see cref="GpuSampler"/>): each step
        /// runs on the token that the step before picked, still on the GPU. The CPU reads each token back
        /// asynchronously, for the streamer and the stopping criteria. <see cref="StepPacer"/> sets how many steps
        /// are scheduled per frame. When a stopping criterion is met, the steps already scheduled are thrown away.
        /// </summary>
        private async Task<int[]> GenerateOnGpuAsync(List<int> ids, int maxLength, GenerationConfig config, StoppingCriteriaList stoppingCriteria,
            BaseStreamer streamer, Random random, bool sync, CancellationToken cancellationToken, Cache userCache) {
            int maxNewTokens = maxLength - ids.Count;
            var cache = userCache ?? CreateCache(config, maxLength);
            var pending = new Queue<(Task<int> token, int frame)>();
            System.Collections.IEnumerator step = null;
            try {
                if (maxNewTokens <= 0) {
                    return ids.ToArray();
                }
                cancellationToken.ThrowIfCancellationRequested();
                int reused = ReusePrefix(cache, ids);
                var logits = await PrefillAsync(ids.GetRange(reused, ids.Count - reused), cache, config.PrefillChunkSize, sync, cancellationToken);
                cancellationToken.ThrowIfCancellationRequested();
                var settings = new GpuSampler.Key(config);
                int vocabSize = logits.shape[-1];
                if (_sampler == null || !_sampler.Settings.Equals(settings) || _sampler.VocabSize != vocabSize) {
                    _sampler?.Dispose();
                    _sampler = null;
                    _sampler = new GpuSampler(settings, vocabSize);
                }
                _sampler.Reset(ids);
                int sampled = 0;
                void Sample(Tensor<float> scores) {
                    using var marker = SampleMarker.Auto();
                    _sampler.Schedule(scores, sampled, config.DoSample ? random.NextDouble() : 0);
                    sampled++;
                    var token = sync ? Task.FromResult(ReadToken(_sampler.Token)) : ReadTokenAsync(_sampler.Token);
                    pending.Enqueue((token, sync ? 0 : UnityEngine.Time.frameCount));
                }
                Sample(logits);
                var pacer = sync ? null : new StepPacer(Pacing);
                var clock = new System.Diagnostics.Stopwatch();
                bool FrameBudgetUsed() => clock.Elapsed.TotalMilliseconds >= pacer.MaxMillisecondsPerFrame;
                bool recompute = false;
                while (true) {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (recompute) {
                        // The next step runs on all tokens: read back the tokens in flight, then compute the cache again.
                        recompute = false;
                        while (pending.Count > 0) {
                            var (token, _) = pending.Dequeue();
                            ids.Add(sync ? token.GetAwaiter().GetResult() : await token);
                            streamer?.Put(new[] { ids[^1] });
                            if (stoppingCriteria.IsDone(ids)) {
                                return ids.ToArray();
                            }
                        }
                        cache.Clear();
                        var recomputed = await PrefillAsync(ids, cache, config.PrefillChunkSize, sync, cancellationToken);
                        cancellationToken.ThrowIfCancellationRequested();
                        Sample(recomputed);
                    }
                    int latency = -1;
                    int steps = 0;
                    int stepsPerFrame = pacer?.StepsPerFrame ?? 1;
                    int inFlight = pacer?.InFlight ?? 1;
                    using (FrameMarker.Auto()) {
                        clock.Restart();
                        while (true) {
                            if (step == null) {
                                bool start = steps < stepsPerFrame && sampled < maxNewTokens && pending.Count < inFlight
                                    && (steps == 0 || !FrameBudgetUsed());
                                if (!start) {
                                    break;
                                }
                                // The input of this step is the last token sampled, after the tokens in the cache.
                                if (RecomputesCache(ids.Count + pending.Count, ids.Count + pending.Count - 1)) {
                                    recompute = true;
                                    break;
                                }
                                if (pacer == null || !pacer.SpreadStepsOverFrames) {
                                    using (StepMarker.Auto()) {
                                        Run(_sampler.Token, cache);
                                    }
                                    Sample((Tensor<float>)_worker.PeekOutput(_logits));
                                    steps++;
                                    continue;
                                }
                                step = RunInParts(_sampler.Token, cache, FrameBudgetUsed);
                            }
                            // A step spread over frames: schedule its layers until the frame budget is used.
                            bool more;
                            using (StepMarker.Auto()) {
                                more = step.MoveNext();
                            }
                            if (more) {
                                break;
                            }
                            step = null;
                            Sample((Tensor<float>)_worker.PeekOutput(_logits));
                            steps++;
                        }
                        using (TokensMarker.Auto()) {
                            while (pending.Count > 0 && pending.Peek().token.IsCompleted) {
                                var (token, frame) = pending.Dequeue();
                                // The token is done, so this does not wait.
                                int next = token.GetAwaiter().GetResult();
                                latency = sync ? 0 : UnityEngine.Time.frameCount - frame;
                                ids.Add(next);
                                streamer?.Put(new[] { next });
                                if (stoppingCriteria.IsDone(ids)) {
                                    return ids.ToArray();
                                }
                            }
                        }
                        if (pending.Count == 0 && sampled >= maxNewTokens) {
                            return ids.ToArray();
                        }
                    }
                    if (!sync) {
                        if (GenerationFrame == null) {
                            await UnityEngine.Awaitable.NextFrameAsync(cancellationToken);
                        } else {
                            await GenerationFrame(cancellationToken);
                        }
                        pacer.EndFrame(UnityEngine.Time.unscaledDeltaTime, latency, limited: steps == stepsPerFrame);
                    }
                }
            } catch {
                userCache?.Clear();
                throw;
            } finally {
                // A step still spread over frames: its inputs are freed, and the cache is thrown away.
                (step as IDisposable)?.Dispose();
                // Speculative tokens can still be reading from the sampler after a stop or cancellation.
                // Finish those requests before the caller can dispose the model and its sampler.
                if (pending.Count > 0) {
                    try {
                        await Task.WhenAll(pending.Select(item => item.token));
                    } catch (Exception exception) {
                        UnityEngine.Debug.LogException(exception);
                    }
                }
                if (userCache == null) {
                    cache.Dispose();
                } else {
                    KeepTokens(userCache, ids);
                }
                streamer?.End();
            }
        }

        // The Editor advances on EditorApplication.update outside Play Mode.
        internal Func<CancellationToken, Task> GenerationFrame { get; set; }

        private static int ReadToken(Tensor<int> token) {
            using var cpu = token.ReadbackAndClone();
            return cpu[0];
        }

        /// <summary>
        /// Requests the readback now, so that it reads this token before the next step overwrites it.
        /// </summary>
        private static async Task<int> ReadTokenAsync(Tensor<int> token) {
            using var cpu = await token.ReadbackAndCloneAsync();
            return cpu[0];
        }

        /// <summary>
        /// The logits processors that the config asks for, in the order of transformers.
        /// </summary>
        public LogitsProcessorList GetLogitsProcessor(GenerationConfig config, int promptLength) => CreateLogitsProcessor(config, promptLength);

        internal static LogitsProcessorList CreateLogitsProcessor(GenerationConfig config, int promptLength) {
            var processors = new LogitsProcessorList();
            if (config.RepetitionPenalty != 1f) {
                processors.Add(new RepetitionPenaltyLogitsProcessor(config.RepetitionPenalty));
            }
            if (config.MinNewTokens > 0 && config.EosTokenId != null) {
                processors.Add(new MinNewTokensLengthLogitsProcessor(promptLength, config.MinNewTokens.Value, config.EosTokenId));
            }
            if (config.DoSample) {
                if (config.Temperature != 1f) {
                    processors.Add(new TemperatureLogitsWarper(config.Temperature));
                }
                if (config.TopK > 0) {
                    processors.Add(new TopKLogitsWarper(config.TopK));
                }
                if (config.TopP < 1f) {
                    processors.Add(new TopPLogitsWarper(config.TopP));
                }
                if (config.MinP != null) {
                    processors.Add(new MinPLogitsWarper(config.MinP.Value));
                }
            }
            return processors;
        }

        /// <summary>
        /// The stopping criteria that the config asks for.
        /// </summary>
        public StoppingCriteriaList GetStoppingCriteria(GenerationConfig config, int maxLength) {
            var criteria = new StoppingCriteriaList { new MaxLengthCriteria(maxLength) };
            if (config.MaxTime != null) {
                criteria.Add(new MaxTimeCriteria(config.MaxTime.Value));
            }
            if (config.EosTokenId != null && config.EosTokenId.Length > 0) {
                criteria.Add(new EosTokenCriteria(config.EosTokenId));
            }
            return criteria;
        }

        internal static int ArgMax(float[] scores) {
            int best = 0;
            for (int i = 1; i < scores.Length; i++) {
                if (scores[i] > scores[best]) {
                    best = i;
                }
            }
            return best;
        }

        /// <summary>
        /// Draws one token from the softmax of the scores, with a uniform random number in [0, 1).
        /// </summary>
        internal static int Multinomial(float[] scores, double draw) {
            float[] probabilities = TopPLogitsWarper.Softmax(scores);
            for (int i = 0; i < probabilities.Length; i++) {
                draw -= probabilities[i];
                if (draw < 0) {
                    return i;
                }
            }
            return ArgMax(scores);
        }
    }
}
