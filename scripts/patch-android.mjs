// Запускается ПОСЛЕ `npx cap add android`: донастраивает сгенерированный Android-проект.
// Каждый шаг терпимо относится к отсутствию файла — сборка не должна падать из-за косметики.
import { readFileSync, writeFileSync, existsSync, mkdirSync, copyFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const app = join(root, 'android', 'app');
const log = (m) => console.log('[patch-android] ' + m);

// 1) Манифест: микрофон для голосового ввода, запрет cleartext-трафика
const manifestPath = join(app, 'src', 'main', 'AndroidManifest.xml');
if (existsSync(manifestPath)) {
  let xml = readFileSync(manifestPath, 'utf8');
  const need = [
    '<uses-permission android:name="android.permission.INTERNET" />',
    '<uses-permission android:name="android.permission.RECORD_AUDIO" />',
    '<uses-permission android:name="android.permission.MODIFY_AUDIO_SETTINGS" />',
    '<uses-feature android:name="android.hardware.microphone" android:required="false" />'
  ];
  const key = (line) => line.match(/android:name="([^"]+)"/)[1];
  const add = need.filter((l) => !xml.includes(key(l)));
  if (add.length) { xml = xml.replace('<application', add.join('\n    ') + '\n\n    <application'); log('манифест: добавлено ' + add.length + ' записей'); }
  if (!xml.includes('usesCleartextTraffic')) xml = xml.replace('<application', '<application android:usesCleartextTraffic="false"');
  writeFileSync(manifestPath, xml);
} else log('ВНИМАНИЕ: AndroidManifest.xml не найден');

// 2) Версия приложения из номера запуска сборки
const gradlePath = join(app, 'build.gradle');
if (existsSync(gradlePath)) {
  const run = parseInt(process.env.GITHUB_RUN_NUMBER || '1', 10) || 1;
  let g = readFileSync(gradlePath, 'utf8');
  g = g.replace(/versionCode\s+\d+/, `versionCode ${run}`).replace(/versionName\s+"[^"]*"/, `versionName "1.0.${run}"`);
  writeFileSync(gradlePath, g); log(`версия: 1.0.${run} (код ${run})`);
}

// 3) Иконки запуска
const resSrc = join(root, 'scripts', 'android-res');
const resDst = join(app, 'src', 'main', 'res');
if (existsSync(resSrc) && existsSync(resDst)) {
  let n = 0;
  for (const dir of readdirSync(resSrc)) {
    const dst = join(resDst, dir); mkdirSync(dst, { recursive: true });
    for (const f of readdirSync(join(resSrc, dir))) { copyFileSync(join(resSrc, dir, f), join(dst, f)); n++; }
  }
  const valuesDir = join(resDst, 'values'); mkdirSync(valuesDir, { recursive: true });
  writeFileSync(join(valuesDir, 'ic_launcher_background.xml'), '<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">#19142A</color>\n</resources>\n');
  log(`иконки: скопировано файлов ${n}`);
} else log('иконки пропущены (нет каталога ресурсов)');
