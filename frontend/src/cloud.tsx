/**
 * Optional accounts and saved attempt summaries backed by Supabase.
 *
 * Everything here renders nothing when Supabase is not configured, so local
 * analysis keeps working without cloud settings. Row-level security in
 * supabase/migrations limits each signed-in user to their own attempts.
 * Summaries are written by the browser: treat them as user records, not
 * results certified by the inference server.
 */
import {useEffect, useRef, useState} from 'react'
import type {Session} from '@supabase/supabase-js'
import {supabase} from './lib/supabase'

export const cloudEnabled = supabase !== null

const PAGE = 10

/** Row shape of public.attempts. */
type AttemptRow = {
  id: string
  created_at: string
  title: string
  route_colour: string | null
  duration_seconds: number | null
  completed: boolean
  summary: Record<string, unknown>
}

/** Fields the analysis screen supplies when offering to save an attempt. */
export type AttemptDraft = Omit<AttemptRow, 'id' | 'created_at'>

/** Restore the stored session and follow sign-in and sign-out events. */
export function useSession() {
  const [session, setSession] = useState<Session | null>(null)
  useEffect(() => {
    if (!supabase) return
    let live = true
    supabase.auth.getSession().then(({data}) => { if (live) setSession(data.session) })
    const {data} = supabase.auth.onAuthStateChange((_event, next) => setSession(next))
    return () => { live = false; data.subscription.unsubscribe() }
  }, [])
  return session
}

const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong.'

export function Account({session}: {session: Session | null}) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  if (!supabase) return null
  const client = supabase

  async function submit(create: boolean) {
    setBusy(true); setStatus('')
    try {
      const {data, error} = create
        ? await client.auth.signUp({email, password, options: {emailRedirectTo: location.origin}})
        : await client.auth.signInWithPassword({email, password})
      if (error) throw error
      setPassword('')
      if (create && !data.session) setStatus('Check your email to confirm the account, then sign in.')
    } catch (error) { setStatus(message(error)) } finally { setBusy(false) }
  }

  if (session) return <section className="card"><h2>Account</h2>
    <p className="file-name">Signed in as {session.user.email}</p>
    <button onClick={() => client.auth.signOut()}>Sign out</button>
  </section>

  return <section className="card"><h2>Account <small>optional</small></h2>
    <p>Sign in to save attempt summaries. Analysis works without an account.</p>
    <form className="account" onSubmit={event => { event.preventDefault(); submit(false) }}>
      <label>Email <input type="email" autoComplete="email" required value={email} onChange={e => setEmail(e.target.value)}/></label>
      <label>Password <input type="password" autoComplete="current-password" required minLength={6} value={password} onChange={e => setPassword(e.target.value)}/></label>
      <div className="row">
        <button className="primary" disabled={busy}>Sign in</button>
        <button type="button" disabled={busy || !email || password.length < 6}
          onClick={() => submit(true)}>Create account</button>
      </div>
    </form>
    {status && <p role="alert">{status}</p>}
  </section>
}

/**
 * Save one analysed attempt. The ID is generated once per mounted draft and
 * reused on retry, so a retried save cannot create a duplicate row. Remount
 * with a new key for each new analysis.
 */
export function SaveAttempt({session, draft, onSaved}: {session: Session | null; draft: AttemptDraft; onSaved: () => void}) {
  const id = useRef<string | null>(null)
  const [title, setTitle] = useState(draft.title)
  const [state, setState] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle')
  const [error, setError] = useState('')
  if (!supabase) return null
  if (!session) return <p>Sign in to save this attempt.</p>
  const client = supabase

  async function save() {
    id.current ??= crypto.randomUUID()
    setState('saving'); setError('')
    const {error} = await client.from('attempts').insert({...draft, title: title.trim() || draft.title, id: id.current})
    // 23505: a previous try already stored this ID before the response was lost.
    if (error && error.code !== '23505') { setState('error'); setError(error.message); return }
    setState('saved'); onSaved()
  }

  return <div className="save">
    <label>Attempt name <input maxLength={120} value={title} disabled={state === 'saving' || state === 'saved'} onChange={e => setTitle(e.target.value)}/></label>
    <button className="primary" disabled={state === 'saving' || state === 'saved'} onClick={save}>
      {state === 'saved' ? 'Saved' : state === 'saving' ? 'Saving…' : state === 'error' ? 'Retry save' : 'Save attempt'}
    </button>
    {error && <p role="alert">{error}</p>}
  </div>
}

/** The signed-in user's saved attempts, newest first, with paging and deletion. */
export function History({session, refresh}: {session: Session | null; refresh: number}) {
  const [rows, setRows] = useState<AttemptRow[]>([])
  const [page, setPage] = useState(0)
  const [more, setMore] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [confirming, setConfirming] = useState<string>()
  const [retry, setRetry] = useState(0)
  const user = session?.user.id

  // Drop cached rows whenever the account changes, including sign-out.
  useEffect(() => { setRows([]); setPage(0); setConfirming(undefined) }, [user])

  useEffect(() => {
    if (!supabase || !user) return
    let live = true
    setLoading(true); setError('')
    supabase.from('attempts')
      .select('id,created_at,title,route_colour,duration_seconds,completed,summary')
      .order('created_at', {ascending: false})
      .range(page * PAGE, page * PAGE + PAGE) // One extra row reveals a next page.
      .then(({data, error}) => {
        if (!live) return
        if (error) setError(error.message)
        else { setRows((data ?? []).slice(0, PAGE)); setMore((data ?? []).length > PAGE) }
        setLoading(false)
      })
    return () => { live = false }
  }, [user, page, refresh, retry])

  if (!supabase || !session) return null
  const client = supabase

  async function remove(id: string) {
    const {error} = await client.from('attempts').delete().eq('id', id)
    setConfirming(undefined)
    if (error) setError(error.message)
    else if (rows.length === 1 && page > 0) setPage(page - 1)
    else setRetry(n => n + 1)
  }

  return <section className="card"><h2>Saved attempts</h2>
    {loading && <p role="status">Loading…</p>}
    {error && <p role="alert">{error} <button onClick={() => setRetry(n => n + 1)}>Retry</button></p>}
    {!loading && !error && !rows.length && <p>{page ? 'No more attempts.' : 'No saved attempts yet. Analyse a clip, then save it.'}</p>}
    <ul className="history">{rows.map(row => <li key={row.id}>
      <strong>{row.title}</strong>
      <span>{new Date(row.created_at).toLocaleString()} · {row.route_colour ?? 'route unset'} · {row.duration_seconds === null ? '—' : row.duration_seconds.toFixed(1) + ' s'} · {row.completed ? 'finish confirmed' : 'not confirmed'}</span>
      {confirming === row.id
        ? <span className="row"><button onClick={() => remove(row.id)}>Confirm delete</button><button onClick={() => setConfirming(undefined)}>Keep</button></span>
        : <button onClick={() => setConfirming(row.id)}>Delete</button>}
    </li>)}</ul>
    {(page > 0 || more) && <div className="row">
      <button disabled={!page || loading} onClick={() => setPage(page - 1)}>Newer</button>
      <button disabled={!more || loading} onClick={() => setPage(page + 1)}>Older</button>
    </div>}
    <p className="notice">Saved summaries are your own records of estimated contacts, not verified results.</p>
  </section>
}
