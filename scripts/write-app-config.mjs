// Записывает публичный адрес сервера в www/app-config.js (необязательно).
// Берётся из переменной репозитория GitHub MIO_SERVER_URL (Settings → Variables), НЕ из секретов.
import { writeFileSync } from 'node:fs';
const raw = (process.env.MIO_SERVER_URL || '').trim();
let url = '';
try { const u = new URL(raw); if (u.protocol === 'https:') url = u.origin + u.pathname.replace(/\/+$/, ''); } catch { /* пусто */ }
writeFileSync('www/app-config.js',
`// Сгенерировано при сборке. Адрес сервера не секрет. API-ключей здесь быть не должно.
window.MIO_DEFAULTS = { serverUrl: ${JSON.stringify(url)} };
`);
console.log(url ? `app-config.js: адрес сервера записан (${url})` : 'app-config.js: адрес не задан — его нужно будет ввести в приложении');
