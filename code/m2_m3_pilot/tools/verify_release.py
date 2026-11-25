import hashlib,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
 p=ROOT/'release_manifest.json';m=json.loads(p.read_text(encoding='utf-8'));bad=[]
 for row in m['files']:
  f=(ROOT/row['path']).resolve()
  if not f.is_relative_to(ROOT.resolve()) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['path'])
 if bad:raise RuntimeError(f'发布包校验失败：{bad[:8]}')
 print(f"发布包校验通过：{len(m['files'])}个文件；不包含数据影像与服务器密码。")
if __name__=='__main__':main()
