const resultsEl = document.getElementById('results');
const countEl = document.getElementById('count');
const searchInput = document.getElementById('searchInput');
const sectionFilter = document.getElementById('sectionFilter');

let allRecords = [];

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function render(records) {
  countEl.textContent = records.length;
  if (!records.length) {
    resultsEl.innerHTML = '<div class="card">没有匹配到记录，请换一个关键词。</div>';
    return;
  }

  resultsEl.innerHTML = records.map((item) => {
    const section = item.section || '未知分类';
    const commonName = item.common_name || '未命名';
    const scientificName = item.scientific_name || '未提供';
    const description = item.description ? item.description.slice(0, 220) : '暂无描述';
    const size = item.size ? `<span class="badge">${escapeHtml(item.size)}</span>` : '';
    return `
      <article class="card">
        <h3>${escapeHtml(commonName)}</h3>
        <div class="meta">${escapeHtml(scientificName)} · 页码 ${item.page}</div>
        <div>${size}<span class="badge">${escapeHtml(section)}</span></div>
        <p class="description">${escapeHtml(description)}${item.description && item.description.length > 220 ? '…' : ''}</p>
      </article>
    `;
  }).join('');
}

function filterRecords() {
  const term = searchInput.value.trim().toLowerCase();
  const section = sectionFilter.value;
  const filtered = allRecords.filter((item) => {
    const text = [item.common_name, item.scientific_name, item.section, item.family, item.description, item.size].filter(Boolean).join(' ').toLowerCase();
    const matchesText = !term || text.includes(term);
    const matchesSection = !section || item.section === section;
    return matchesText && matchesSection;
  });
  render(filtered);
}

async function init() {
  const res = await fetch('../data/species.json');
  allRecords = await res.json();
  const sections = [...new Set(allRecords.map((item) => item.section).filter(Boolean))].sort();
  sections.forEach((section) => {
    const opt = document.createElement('option');
    opt.value = section;
    opt.textContent = section;
    sectionFilter.appendChild(opt);
  });
  searchInput.addEventListener('input', filterRecords);
  sectionFilter.addEventListener('change', filterRecords);
  render(allRecords);
}

init().catch((err) => {
  resultsEl.innerHTML = '<div class="card">加载数据失败：' + escapeHtml(String(err)) + '</div>';
});
