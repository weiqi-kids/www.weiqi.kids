import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import principles from '../data/principles.json';
import { site, association, campRules } from '../data/site.js';

export const prerender = true;

// 給 AI 助理讀的網站摘要（llms.txt）。清單由內容集合產生，新增文章不必手動維護。
export const GET: APIRoute = async () => {
  const pages = await getCollection('pages');
  const list = (prefix: string) =>
    pages
      .filter((p) => p.data.kind === 'knowledge' && p.data.path.startsWith(prefix))
      .sort((a, b) => a.data.path.localeCompare(b.data.path))
      .map((p) => `- [${p.data.title}](${site.url}${p.data.path})${p.data.description ? `: ${p.data.description}` : ''}`)
      .join('\n');
  const link = (title: string, path: string, desc: string) => `- [${title}](${site.url}${path}): ${desc}`;
  const fee = campRules.minFee.toLocaleString('en-US');

  const body = `# ${site.name}

> ${site.legalName}（${site.alternateName}）的官方網站。協會由因圍棋結緣的跨產業會員組成，主辦好棋寶寶棋聚與 AI 共學營，並整理圍棋與 AI 的公開知識。

- 立案字號：${association.registrationNo}
- 成立日期：${association.foundedDate}
- 理事長：${association.chairman.name}
- 會址：${association.address}
- 聯絡信箱：${site.email}

## 這一手的道理

${link('十個人生處境', '/moves/', '圍棋十訣對應的十個處境')}
${principles.map((p) => link(`${p.rule}：${p.situation}`, `/moves/${p.id}/`, p.line)).join('\n')}
${link('擺棋直播', '/live/', '圍棋與西洋棋的棋盤直播，觀看不用登入')}

## 協會

${link('協會介紹', '/association/about/', '會員組成、主辦活動與會員制度')}
${link('協會成員', '/association/members/', '各行業會員的介紹')}
${link('協會章程', '/association/charter/', '章程全文')}
${link('立案文件', '/association/registration/', '立案證書與核准函全文')}
${link('加入協會', '/join/', '會員類別、會費與申請方式')}
${link('聯絡協會', '/contact/', '各類問題的聯絡管道')}

## 活動

${link('好棋寶寶棋聚', '/gatherings/', '圍棋交流活動與目前場次')}
${link('歷史棋聚', '/gatherings/archive/', '過去活動的紀錄與照片')}
${link('AI 共學營', '/camp/', `每團 ${campRules.teaching} 堂主題教學加 ${campRules.practice} 週實作，為期 ${campRules.duration}；團費由講師訂，最低新臺幣 ${fee} 元，不必入會`)}
${link('共學營參加流程', '/camp/how-it-works/', '從看成果、登記想學到開團的步驟')}
${link('共學營常見問題', '/camp/faq/', '費用、資格與退款')}

## 學圍棋

${list('/knowledge/go/')}
${link('棋士生日', '/knowledge/go/birthdays/', '台灣、日本、韓國、中國圍棋職業棋士的生日，可依月份和地區查')}

## 圍棋 AI：AlphaGo 與 KataGo

${list('/knowledge/ai-go/')}

## AI 時代與產業應用

${list('/knowledge/ai/')}
`;
  return new Response(body, { headers: { 'content-type': 'text/plain; charset=utf-8' } });
};
