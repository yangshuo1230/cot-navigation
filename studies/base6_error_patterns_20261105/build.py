from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parent
pages=[ROOT/'attention_long_20261031/token_explorer.html',ROOT/'attention_long_20261031/token_explorer_no.html']+list((ROOT/'base6_natural_errors_20261105/explorer').glob('*.html'))
tag='<script src="/base6_error_patterns_20261105/errors.js?v=20261106r2"></script>'
for p in pages:
 s=p.read_text(encoding='utf-8')
 if '/base6_error_patterns_20261105/errors.js' not in s:s=s.replace('</html>',tag+'</html>')
 s=s.replace('/base6_error_patterns_20261105/errors.js?v=20261106"','/base6_error_patterns_20261105/errors.js?v=20261106r2"')
 s=s.replace('/base6_error_patterns_20261105/trace_view.js?v=20261106"','/base6_error_patterns_20261105/trace_view.js?v=20261106r2"')
 s=s.replace('/base6_error_patterns_20261105/errors.js?v=20261105"','/base6_error_patterns_20261105/errors.js?v=20261106r2"')
 if '/base6_error_patterns_20261105/trace_view.js' not in s:s=s.replace('</html>','<script src="/base6_error_patterns_20261105/trace_view.js?v=20261106r2"></script></html>')
 p.write_text(s,encoding='utf-8')
print('Integrated',len(pages),'original-base pages')
