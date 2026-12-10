-- Saved climbing attempts, readable and writable only by their owner.
-- Summaries are written by the browser, so they are user records rather than
-- results certified by the inference server.
begin;

create table public.attempts (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  created_at timestamptz not null default now(),
  title text not null check (char_length(title) between 1 and 120),
  route_colour text,
  duration_seconds double precision check (duration_seconds >= 0),
  completed boolean not null default false,
  summary jsonb not null default '{}'::jsonb,
  schema_version integer not null default 1
);
create index attempts_owner_time on public.attempts(owner_id, created_at desc);
alter table public.attempts enable row level security;
revoke all on public.attempts from public, anon, authenticated;
grant select, insert, update, delete on public.attempts to authenticated;

create policy own_read on public.attempts for select to authenticated
  using ((select auth.uid()) = owner_id);
create policy own_insert on public.attempts for insert to authenticated
  with check ((select auth.uid()) = owner_id);
create policy own_edit on public.attempts for update to authenticated
  using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy own_delete on public.attempts for delete to authenticated
  using ((select auth.uid()) = owner_id);

-- Optional private replay files under USER_UUID/ATTEMPT_UUID/...
-- Accept the formats the client produces: MP4 or WebM video and JSON timelines.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('climb-media', 'climb-media', false, 209715200,
        array['video/mp4', 'video/webm', 'application/json']);

create policy media_read on storage.objects for select to authenticated
  using (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy media_insert on storage.objects for insert to authenticated
  with check (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy media_delete on storage.objects for delete to authenticated
  using (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);

commit;
