// Row-level security checks for saved attempts and replay storage.
//
// Runs against a Supabase project with the migrations applied, normally the
// local stack:
//   supabase start
//   eval "$(supabase status -o env | sed 's/^/export /')"
//   SUPABASE_URL=$API_URL SUPABASE_ANON_KEY=$ANON_KEY npm --prefix frontend test
//
// Each run signs up two fresh users through the public API, exactly as the
// browser does, so privileged sessions cannot mask a missing policy.
import assert from 'node:assert/strict'
import {randomUUID} from 'node:crypto'
import {before, describe, test} from 'node:test'
import {createClient} from '@supabase/supabase-js'

const url = process.env.SUPABASE_URL
const key = process.env.SUPABASE_ANON_KEY
const options = {auth: {persistSession: false, autoRefreshToken: false}}

async function user() {
  const client = createClient(url, key, options)
  const email = `rls-${randomUUID()}@example.test`
  const {data, error} = await client.auth.signUp({email, password: randomUUID()})
  assert.ifError(error)
  assert.ok(data.session, 'Disable email confirmation on the test project')
  return {client, id: data.user.id}
}

const attempt = () => ({id: randomUUID(), title: 'RLS check', duration_seconds: 12.5, completed: true, summary: {source: 'test'}})

describe('attempts and climb-media isolation', {skip: !url || !key ? 'Set SUPABASE_URL and SUPABASE_ANON_KEY' : false}, () => {
  let a, b, anon, row
  before(async () => {
    ;[a, b] = await Promise.all([user(), user()])
    anon = createClient(url, key, options)
    row = attempt()
    const {error} = await a.client.from('attempts').insert(row)
    assert.ifError(error)
  })

  test('the owner reads their attempt and owner_id defaults to them', async () => {
    const {data, error} = await a.client.from('attempts').select('id,owner_id').eq('id', row.id)
    assert.ifError(error)
    assert.deepEqual(data, [{id: row.id, owner_id: a.id}])
  })

  test('another user cannot read, edit or delete it', async () => {
    const read = await b.client.from('attempts').select('id').eq('id', row.id)
    assert.deepEqual(read.data, [])
    const edit = await b.client.from('attempts').update({title: 'taken'}).eq('id', row.id).select()
    assert.deepEqual(edit.data, [])
    const removed = await b.client.from('attempts').delete().eq('id', row.id).select()
    assert.deepEqual(removed.data, [])
    const still = await a.client.from('attempts').select('title').eq('id', row.id).single()
    assert.equal(still.data.title, 'RLS check')
  })

  test('nobody can write a row owned by someone else or reassign ownership', async () => {
    const forged = await b.client.from('attempts').insert({...attempt(), owner_id: a.id})
    assert.ok(forged.error, 'insert with another owner_id must fail')
    const own = attempt()
    assert.ifError((await b.client.from('attempts').insert(own)).error)
    const moved = await b.client.from('attempts').update({owner_id: a.id}).eq('id', own.id)
    assert.ok(moved.error, 'reassigning owner_id must fail')
  })

  test('signed-out clients cannot read or write attempts', async () => {
    const read = await anon.from('attempts').select('id')
    assert.ok(read.error || read.data.length === 0)
    const write = await anon.from('attempts').insert(attempt())
    assert.ok(write.error)
  })

  test('replay files are private to the owner folder', async () => {
    const path = `${a.id}/${row.id}/timeline.json`
    const file = new Blob(['{"frames":[]}'], {type: 'application/json'})
    assert.ifError((await a.client.storage.from('climb-media').upload(path, file, {contentType: 'application/json'})).error)
    assert.ifError((await a.client.storage.from('climb-media').download(path)).error)
    assert.ok((await b.client.storage.from('climb-media').download(path)).error, 'other user read')
    assert.ok((await anon.storage.from('climb-media').download(path)).error, 'anonymous read')
    const intrude = await b.client.storage.from('climb-media').upload(`${a.id}/${randomUUID()}/timeline.json`, file, {contentType: 'application/json'})
    assert.ok(intrude.error, 'upload into another user folder')
    const wrongType = await a.client.storage.from('climb-media').upload(`${a.id}/${row.id}/note.txt`, new Blob(['x'], {type: 'text/plain'}), {contentType: 'text/plain'})
    assert.ok(wrongType.error, 'bucket rejects unexpected MIME types')
    assert.ifError((await a.client.storage.from('climb-media').remove([path])).error)
  })

  test('the owner can delete their attempt', async () => {
    const {data, error} = await a.client.from('attempts').delete().eq('id', row.id).select('id')
    assert.ifError(error)
    assert.equal(data.length, 1)
  })
})
