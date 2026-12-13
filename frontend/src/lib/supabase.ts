import {createClient, type SupabaseClient} from '@supabase/supabase-js'

// Accounts and saved attempts are optional. Without both variables the app
// runs local analysis only. Every VITE_ value ships to the browser, so only a
// publishable (anon) key belongs here, never a service or secret key.
const url = import.meta.env.VITE_SUPABASE_URL
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY

export const supabase: SupabaseClient | null = url && key ? createClient(url, key) : null
