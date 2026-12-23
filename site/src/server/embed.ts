import { env } from 'cloudflare:workers';
export const embed = async (text: string[]) => ((await env.AI.run('@cf/baai/bge-m3', { text })) as { data: number[][] }).data;
