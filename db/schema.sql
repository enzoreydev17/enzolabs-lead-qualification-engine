-- Supabase / Postgres audit log for the Lead Qualification Engine.
-- Run in Supabase Studio -> SQL Editor -> New query.

create table if not exists lead_scores (
  id                  bigserial primary key,
  received_at         timestamptz not null default now(),
  full_name           text,
  email               text,
  company             text,
  source              text,
  tier                text check (tier in ('Hot','Warm','Cold')),
  blended_score       int,
  ml_score            numeric(5,2),
  bant_score          int,
  score_gap           numeric(5,2),
  models_disagree     boolean default false,
  unknown_bant_fields int,
  routing_reason      text,
  enrichment_status   text,
  qa_passed           boolean,
  ml_drivers          jsonb,
  bant_breakdown      jsonb,
  created_at          timestamptz not null default now()
);

create index if not exists idx_lead_scores_tier       on lead_scores (tier);
create index if not exists idx_lead_scores_received   on lead_scores (received_at desc);
create index if not exists idx_lead_scores_disagree   on lead_scores (models_disagree)
  where models_disagree = true;

-- n8n connects as the postgres role, which bypasses RLS. Enabling it anyway
-- means the anon/public API key cannot read your leads if you ever expose it.
alter table lead_scores enable row level security;

-- ---------------------------------------------------------------------------
-- The queries behind your portfolio dashboard
-- ---------------------------------------------------------------------------

-- Tier distribution
-- select tier, count(*), round(avg(blended_score),1) as avg_score
-- from lead_scores group by tier order by avg_score desc;

-- How often the model and the LLM disagree -- the number worth publishing
-- select
--   count(*) filter (where models_disagree) as disagreements,
--   count(*)                                as total,
--   round(100.0 * count(*) filter (where models_disagree) / nullif(count(*),0), 1) as pct
-- from lead_scores;

-- Where the disagreements live: does the model or the agent run hotter?
-- select
--   case when ml_score > bant_score then 'model higher' else 'agent higher' end as side,
--   count(*), round(avg(score_gap),1) as avg_gap
-- from lead_scores where models_disagree group by 1;

-- Enrichment reliability
-- select enrichment_status, count(*) from lead_scores group by 1;
