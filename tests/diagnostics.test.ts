import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { createRequire } from 'node:module'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import { TopicProjectionError } from '@diqier/stratagate'
import { describe, expect, it, vi } from 'vitest'
import { containsCredentials, DiagnosticsRecorder, diagnosticCategory, diagnosticText, formatLocalDay, observeModelStream } from '../src/diagnostics.js'
import { ModelJsonResponseError } from '../src/json-response.js'

const scope = { namespace: 'test:one', stage: 'extractor' as const }
const route = { provider: 'test', model: 'test' }
async function consume(stream: AsyncIterable<StreamChunk>) { const chunks = []; for await (const chunk of stream) chunks.push(chunk); return chunks }

describe('local operational diagnostics', () => {
  it.each(['Bearer abc', 'Token abc', 'basic abcdefgh', 'token mysecret', 'Bearer abc!def', 'Token abc!def', 'Authorization: basic a', 'password=a', 'Password=ab'])('fully redacts %s', value => {
    expect(containsCredentials(value)).toBe(true)
    expect(diagnosticText(value)).toBe('[credential]')
  })
  it.each(['Token 预算 2000', 'token 消耗', 'Token budget', 'Token budget.', 'Basic 认证', 'basic authentication', '(Token limit)'])('keeps ordinary documentation: %s', value => {
    expect(containsCredentials(value)).toBe(false)
    expect(diagnosticText(value)).toBe(value)
  })
  it('discounts legacy daily cache reads before and after merging new usage', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'diagnostics-legacy-'))
    const filename = join(directory, 'memory.db')
    const recorder = new DiagnosticsRecorder(filename)
    try {
      recorder.todayStageUsage('dreamingStep')
      const db = new DatabaseSync(filename)
      const version = String(createRequire(import.meta.url)('../package.json').version)
      db.prepare('INSERT INTO stratagate_dsh_diagnostic_daily VALUES (?, ?, ?, ?, ?, ?)').run(
        'legacy', formatLocalDay(Date.now()), 'dreamingStep', '', version,
        JSON.stringify({ totalTokens: 1000, cacheReadTokens: 800, modelCalls: 1 }),
      )
      expect(recorder.todayStageUsage('dreamingStep')).toMatchObject({ reportedTokens: 280, rawReportedTokens: 1000, cacheReadTokens: 800 })
      recorder.record({ namespace: 'legacy', stage: 'dreamingStep' }, { totalTokens: 120, inputTokens: 10, outputTokens: 10, cacheReadTokens: 100, modelCalls: 1 })
      expect(recorder.todayStageUsage('dreamingStep').reportedTokens).toBe(310)
      recorder.flush()
      expect(recorder.todayStageUsage('dreamingStep')).toMatchObject({ reportedTokens: 310, rawReportedTokens: 1120, cacheReadTokens: 900, calls: 2 })
      db.close()
    } finally { recorder.close(); await rm(directory, { recursive: true, force: true }) }
  })
  it('weights cached reads per call and uses the same local day before and after flushing', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date(2026, 11, 8, 23, 30))
    const recorder = new DiagnosticsRecorder(':memory:')
    try {
      const dreaming = { namespace: 'proj:a', stage: 'dreamingStep' as const }
      recorder.record(dreaming, { modelCalls: 1, inputTokens: 100, outputTokens: 20, cacheWriteTokens: 10, cacheReadTokens: 1000, totalTokens: 1130 })
      recorder.record(dreaming, { modelCalls: 1, inputTokens: 10, outputTokens: 5, totalTokens: 30 })
      const expected = { day: formatLocalDay(Date.now()), reportedTokens: 260, rawReportedTokens: 1160, cacheReadTokens: 1000, cacheReadWeight: 0.1, effectiveTokens: 260, calls: 2 }
      expect(recorder.todayStageUsage('dreamingStep')).toMatchObject(expected)
      recorder.flush()
      expect(recorder.todayStageUsage('dreamingStep')).toMatchObject(expected)
      expect(recorder.todayStageUsage('dreamingStep', { now: new Date(2026, 11, 9, 0, 1).getTime() }).effectiveTokens).toBe(0)
      expect(recorder.todayStageUsage('dreamingStep', { now: new Date(2026, 11, 8, 0, 1).getTime() }).effectiveTokens).toBe(260)
    } finally { recorder.close(); vi.useRealTimers() }
  })
  it('passes chunks unchanged and counts cache and reasoning without double billing', async () => {
    const recorder = new DiagnosticsRecorder(':memory:')
    const chunks: StreamChunk[] = [
      { type: 'usage', usage: { inputTokens: 10, outputTokens: 20, cacheReadTokens: 30, cacheWriteTokens: 5, reasoningTokens: 12, totalTokens: 65 } },
      { type: 'finish', reason: { kind: 'stop' } },
    ]
    try {
      expect(await consume(observeModelStream(recorder, scope, route, async function* () { yield* chunks }))).toEqual(chunks)
      expect(recorder.snapshot(scope.namespace).totals).toMatchObject({ modelCalls: 1, usageCalls: 1, inputTokens: 10, outputTokens: 20, cacheReadTokens: 30, totalTokens: 65, reasoningTokens: 12 })
      expect(recorder.snapshot('test:other').totals).toEqual({})
    } finally { recorder.close() }
  })

  it('records absent usage as missing and preserves thrown errors and cancellations', async () => {
    const recorder = new DiagnosticsRecorder(':memory:')
    const error = new Error('timeout token=private-secret https://private.example/query?q=private')
    try {
      await expect(consume(observeModelStream(recorder, scope, route, async function* () { throw error }))).rejects.toBe(error)
      const result = recorder.snapshot(scope.namespace)
      expect(result.totals).toMatchObject({ modelCalls: 1, modelFailed: 1, missingUsageCalls: 1 })
      expect(result.totals.totalTokens).toBeUndefined()
      expect(result.records[0]?.category).toBe('timeout')
      expect(JSON.stringify(result)).not.toContain('private-secret')
      const id = result.records[0]!.id
      const detail = recorder.snapshot(scope.namespace, { id, details: true })
      expect(detail.records[0]).toHaveProperty('detail')
      expect(JSON.stringify(detail)).not.toMatch(/private-secret|private\.example/)
      expect(recorder.snapshot('test:other', { id, details: true }).records).toEqual([])
      const stream = observeModelStream(recorder, scope, route, async function* () {
        yield { type: 'text-delta', index: 0, text: 'ephemeral source text' } as StreamChunk
      })[Symbol.asyncIterator]()
      await stream.next(); await stream.return?.(undefined)
      expect(recorder.snapshot(scope.namespace).totals.modelCancelled).toBe(1)
    } finally { recorder.close() }
  })

  it('batches writes, persists across restart, and keeps aggregate counts after pruning raw records', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'stratagate-diagnostics-'))
    const filename = join(directory, 'memory.db')
    let recorder = new DiagnosticsRecorder(filename)
    try {
      const db = new DatabaseSync(filename)
      db.exec('CREATE TABLE existing_user_data (value TEXT); INSERT INTO existing_user_data VALUES (\'preserve\')')
      recorder.record(scope, { modelCalls: 1 }, { error: 'timeout' })
      expect(db.prepare("SELECT name FROM sqlite_master WHERE name='stratagate_dsh_diagnostic_records'").get()).toBeUndefined()
      recorder.close(); recorder = new DiagnosticsRecorder(filename)
      expect(recorder.snapshot(scope.namespace).totals.modelCalls).toBe(1)
      for (let batch = 0; batch < 9; batch++) {
        for (let i = 0; i < 250; i++) recorder.record(scope, { modelCalls: 1 }, { error: 'timeout' })
        recorder.flush()
      }
      const result = recorder.snapshot(scope.namespace)
      expect(result.totals.modelCalls).toBe(2251)
      expect(result.totalRecords).toBe(2000)
      expect(result.records).toHaveLength(20)
      expect(result.nextOffset).toBe(20)
      expect(db.prepare('SELECT value FROM existing_user_data').get()).toEqual({ value: 'preserve' })
      db.close()
    } finally { recorder.close(); await rm(directory, { recursive: true, force: true }) }
  })

  it.each(['throw', 'finish'])('counts %s aborts as cancellations and preserves usage', async (ending) => {
    const recorder = new DiagnosticsRecorder(':memory:')
    const abort = new DOMException('The operation was stopped by the user', 'AbortError')
    try {
      const stream = consume(observeModelStream(recorder, scope, route, async function* () {
        yield { type: 'usage', usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 } }
        if (ending === 'throw') throw abort
        yield { type: 'finish', reason: { kind: 'aborted', failure: { message: abort.message } } } as StreamChunk
      }))
      if (ending === 'throw') await expect(stream).rejects.toBe(abort)
      else await stream
      const result = recorder.snapshot(scope.namespace)
      expect(result.totals).toMatchObject({ modelCalls: 1, modelFailed: 0, modelCancelled: 1, totalTokens: 12 })
      expect(result.records[0]?.category).toBe('cancelled')
    } finally { recorder.close() }
  })

  it.each([undefined, {}])('passes through aborted finish with incomplete failure %j', async (failure) => {
    const recorder = new DiagnosticsRecorder(':memory:')
    const usage: StreamChunk = { type: 'usage', usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 } }
    const finish = { type: 'finish', reason: { kind: 'aborted', ...(failure ? { failure } : {}) } } as StreamChunk
    try {
      expect(await consume(observeModelStream(recorder, scope, route, async function* () {
        yield usage
        yield finish
      }))).toEqual([usage, finish])
      const result = recorder.snapshot(scope.namespace)
      expect(result.totals).toMatchObject({ modelCalls: 1, modelFailed: 0, modelCancelled: 1, totalTokens: 12 })
      expect(result.records[0]?.category).toBe('cancelled')
    } finally { recorder.close() }
  })

  it('does not throw or wait on a locked database and reports incomplete collection', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'stratagate-diagnostics-lock-'))
    const filename = join(directory, 'memory.db')
    const recorder = new DiagnosticsRecorder(filename)
    const locker = new DatabaseSync(filename)
    try {
      recorder.record(scope, { tasks: 1 }); recorder.flush()
      locker.exec('BEGIN IMMEDIATE')
      recorder.record(scope, { tasks: 1 })
      expect(() => recorder.flush()).not.toThrow()
      const snapshot = recorder.snapshot(scope.namespace)
      expect(snapshot.coverage.pendingRecords).toBe(1)
      expect(snapshot.coverage.writeFailures).toBeGreaterThan(0)
      locker.exec('ROLLBACK')
      expect(recorder.snapshot(scope.namespace).totals.tasks).toBe(2)
    } finally { locker.close(); recorder.close(); await rm(directory, { recursive: true, force: true }) }
  })

  it('bounds collection pressure and redacts credentials before persistence', () => {
    const recorder = new DiagnosticsRecorder(':memory:')
    try {
      for (let i = 0; i < 300; i++) recorder.record(scope, { errors: 1 })
      expect(recorder.snapshot(scope.namespace).coverage.droppedRecords).toBe(44)
      const text = diagnosticText('Authorization: Bearer abcdefghijklmnop api_key="private secret" sk-private123456789 C:\\Users\\private\\file.txt user@example.com')
      expect(text).not.toMatch(/abcdefghijklmnop|private secret|private123|Users|user@example/)
      expect(diagnosticText(new Error('invalid JSON\nRaw response preview (first 500 chars):\nprivate memory text'))).toBe('invalid JSON')
    } finally { recorder.close() }
  })

  it('marks corrupt rollups as incomplete while leaving feedback diagnostics readable', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'stratagate-diagnostics-corrupt-'))
    const filename = join(directory, 'memory.db')
    const recorder = new DiagnosticsRecorder(filename)
    try {
      recorder.record(scope, { modelCalls: 1, totalTokens: 20, totalTokenCalls: 1 }); recorder.flush()
      const db = new DatabaseSync(filename)
      db.exec("UPDATE stratagate_dsh_diagnostic_daily SET counters_json='invalid'")
      const result = recorder.snapshot(scope.namespace)
      expect(result.coverage.corruptRollups).toBe(1)
      expect(result.observedBackgroundTokenShare).toBeNull()
      expect(result.totals).toEqual({})
      const id = (db.prepare('SELECT id FROM stratagate_dsh_diagnostic_records LIMIT 1').get() as { id: string }).id
      db.prepare("UPDATE stratagate_dsh_diagnostic_records SET record_json='null' WHERE id=?").run(id)
      const corruptedRecord = recorder.snapshot(scope.namespace, { id, details: true })
      expect(corruptedRecord.coverage.corruptRecords).toBe(1)
      expect(corruptedRecord.records).toEqual([])
      db.close()
    } finally { recorder.close(); await rm(directory, { recursive: true, force: true }) }
  })

  it('records estimated usage fallback on failed or missing-usage calls and exposes real-time todayStageUsage', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'stratagate-diagnostics-estimate-'))
    const filename = join(directory, 'memory.db')
    const recorder = new DiagnosticsRecorder(filename)
    try {
      const failScope = { namespace: 'proj:a', stage: 'dailyLetter' as const, estimatedInputTokens: 3200 }
      for await (const _chunk of observeModelStream(recorder, failScope, route, async function* () {
        yield { type: 'text-delta', index: 0, text: '这是一段在超限截断前已经生成的来信草稿内容。' }
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
      })) { /* consume stream */ }
      const snap = recorder.snapshot('proj:a')
      expect(snap.stages.dailyLetter).toMatchObject({
        modelCalls: 1,
        modelFailed: 1,
        missingUsageCalls: 1,
        estimatedUsageCalls: 1,
        estimatedInputTokens: 3200,
      })
      expect(snap.stages.dailyLetter!.estimatedOutputTokens).toBeGreaterThan(0)
      expect(snap.stages.dailyLetter!.estimatedTotalTokens).toBeGreaterThan(3200)
      expect(snap.stages.dailyLetter!.totalTokens).toBeUndefined()

      // Mix flushed reported usage and unflushed pending estimated usage in todayStageUsage().
      recorder.record({ namespace: 'proj:a', stage: 'dreamingStep' }, { modelCalls: 1, totalTokens: 100_000, totalTokenCalls: 1 })
      recorder.flush()
      recorder.record({ namespace: 'proj:b', stage: 'dreamingStep' }, { modelCalls: 1, missingUsageCalls: 1, estimatedTotalTokens: 25_000, estimatedUsageCalls: 1 })
      const usage = recorder.todayStageUsage('dreamingStep')
      expect(usage.reportedTokens).toBe(100_000)
      expect(usage.estimatedTokens).toBe(25_000)
      expect(usage.effectiveTokens).toBe(125_000)
      expect(usage.calls).toBe(2)
    } finally {
      recorder.close()
      await rm(directory, { recursive: true, force: true })
    }
  })

  it('strips Received arguments payloads and avoids false rate-limit, auth, or timeout classifications', () => {
    const rawToolMessage = 'Tool call "stratagate_extract_event_cards": Expected \',\' or \'}\' after property value in JSON at position 3427 (line 1 column 3428)\n\nReceived arguments:\n{"events":[{"summary":"请求超时 401 403","temporal":{"threadId":"20261025_142957_845152"}}]}'
    const codedToolError = Object.assign(new Error(rawToolMessage), { code: 'INVALID_TOOL_ARGUMENTS' })
    const plainToolError = new Error(rawToolMessage)

    expect(diagnosticCategory(codedToolError)).toBe('validation')
    expect(diagnosticCategory(plainToolError)).toBe('validation')
    expect(diagnosticText(codedToolError)).toBe('Tool call "stratagate_extract_event_cards": Expected \',\' or \'}\' after property value in JSON at position 3427 (line 1 column 3428)')
    expect(diagnosticText(codedToolError)).not.toMatch(/Received arguments|142957|请求超时/)

    const previewTimeoutError = new ModelJsonResponseError(
      'StrataGate stratagate_extract_event_cards arguments were invalid: missing required property "events[0].scope"',
      { response: '{"events":[{"summary":"upstream timeout 超时 HTTP 429 401"}]}' },
    )
    expect(diagnosticCategory(previewTimeoutError)).toBe('validation')

    const missingToolCallError = new ModelJsonResponseError(
      'StrataGate model response did not call stratagate_extract_event_cards exactly once',
      { response: 'plain text mentioning timeout and 429' },
    )
    expect(diagnosticCategory(missingToolCallError)).toBe('validation')

    const truncatedJsonError = new ModelJsonResponseError(
      'StrataGate stratagate_extract_event_cards call was truncated before valid arguments',
      { response: '{"events":[' },
    )
    expect(diagnosticCategory(truncatedJsonError)).toBe('token-limit')

    expect(diagnosticCategory(new Error('Tool call "stratagate_project_memory_topics": Expected \',\' or \'}\' in JSON at position 429'))).toBe('validation')
    expect(diagnosticCategory(new Error('Tool call "stratagate_project_memory_topics": Expected \',\' or \'}\' in JSON at position 401'))).toBe('validation')
    expect(diagnosticCategory(new Error('Tool call "stratagate_project_memory_topics": Expected \',\' or \'}\' in JSON at position 403'))).toBe('validation')

    expect(diagnosticCategory(new Error('HTTP 429 Too Many Requests'))).toBe('rate-limit')
    expect(diagnosticCategory(new Error('{"error":{"code":429,"message":"Resource exhausted"}}'))).toBe('rate-limit')
    expect(diagnosticCategory({ code: 'RATE_LIMIT', message: 'slow down' })).toBe('rate-limit')
    expect(diagnosticCategory(new Error('HTTP 401 Unauthorized'))).toBe('authentication')
    expect(diagnosticCategory(new Error('status: 403 denied'))).toBe('authentication')
    expect(diagnosticCategory({ code: 'AUTH', message: 'bad key' })).toBe('authentication')
  })

  it('maps TopicProjectionError categories and preserves error codes from stream finish failures', async () => {
    expect(diagnosticCategory(new TopicProjectionError('schema-invalid', 'tool arguments are not valid JSON'))).toBe('validation')
    expect(diagnosticCategory(new TopicProjectionError('validation-failed', 'every supplied batch Event must be assigned to a topic'))).toBe('validation')
    expect(diagnosticCategory(new TopicProjectionError('max-tokens', 'output token limit reached'))).toBe('token-limit')
    expect(diagnosticCategory(new TopicProjectionError('timeout', 'structured model task timed out'))).toBe('timeout')
    expect(diagnosticCategory(new TopicProjectionError('provider-failed', 'topic input exceeds model context capacity'))).toBe('token-limit')
    expect(diagnosticCategory(new TopicProjectionError('provider-failed', 'provider or route error'))).toBe('internal')

    const rateLimitedTopic = new TopicProjectionError('provider-failed', 'provider or route error')
    Object.defineProperty(rateLimitedTopic, 'cause', { value: Object.assign(new Error('quota hit'), { code: 'RATE_LIMIT' }), configurable: true })
    expect(diagnosticCategory(rateLimitedTopic)).toBe('rate-limit')

    const recorder = new DiagnosticsRecorder(':memory:')
    try {
      await consume(observeModelStream(recorder, scope, route, async function* () {
        yield {
          type: 'finish',
          reason: {
            kind: 'error',
            failure: {
              code: 'INVALID_TOOL_ARGUMENTS',
              message: 'Tool call "stratagate_extract_event_cards": bad JSON\n\nReceived arguments:\n{"threadId":"20261025_142957_845152"}',
            },
          },
        } as unknown as StreamChunk
      }))
      await consume(observeModelStream(recorder, scope, route, async function* () {
        yield {
          type: 'finish',
          reason: { kind: 'error', failure: { code: 'RATE_LIMIT', message: 'busy' } },
        } as unknown as StreamChunk
      }))
      const snap = recorder.snapshot(scope.namespace, { details: true })
      const byDetail = new Map(snap.records.map(record => [record.detail, record.category]))
      expect(byDetail.get('Tool call "stratagate_extract_event_cards": bad JSON')).toBe('validation')
      expect(byDetail.get('busy')).toBe('rate-limit')
      expect(JSON.stringify(snap)).not.toContain('142957')
    } finally {
      recorder.close()
    }
  })
})
