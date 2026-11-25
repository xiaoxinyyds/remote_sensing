"""Download the public PASTIS-R archive only when explicitly invoked."""
import argparse,hashlib,json,pathlib,shutil,stat,subprocess,zipfile
URL='https://zenodo.org/records/5735646/files/PASTIS-R.zip?download=1'
MD5='4887513d6c2d2b07fa935d325bd53e09'

def main():
 p=argparse.ArgumentParser();p.add_argument('--destination',type=pathlib.Path,required=True,help='父目录，例如 /root/autodl-tmp/remote_sensing/datasets');p.add_argument('--archive',type=pathlib.Path);a=p.parse_args()
 a.destination.mkdir(parents=True,exist_ok=True);archive=a.archive or a.destination.parent/'downloads/PASTIS-R.zip';archive.parent.mkdir(parents=True,exist_ok=True)
 if not archive.exists():
  partial=archive.with_suffix('.zip.part')
  if shutil.disk_usage(archive.parent).free < 135*2**30:raise RuntimeError('下载+解压建议至少留135GiB空闲空间。也可直接上传本机已解压的68.3GiB数据目录。')
  if shutil.which('curl') is None:raise RuntimeError('需要curl进行可恢复下载，或自行上传已校验的PASTIS-R.zip并用--archive指定。')
  print('即将下载官方53.7GB数据；这不是代码压缩包。断线后重复同一命令可继续。',flush=True)
  subprocess.run(['curl','--location','--fail','--retry','8','--retry-delay','5','--continue-at','-','--output',str(partial),URL],check=True)
  partial.replace(archive)
 h=hashlib.md5()
 with archive.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 if h.hexdigest()!=MD5:raise ValueError('官方zip MD5不匹配，尚未解压，请保留文件排查下载是否完整')
 target=a.destination.resolve()
 with zipfile.ZipFile(archive) as z:
  for info in z.infolist():
   path=(target/info.filename).resolve()
   if not path.is_relative_to(target) or stat.S_ISLNK(info.external_attr>>16):raise ValueError('zip中有不安全路径或符号链接')
  print('MD5通过，正在解压。已有同名文件将按官方zip内容恢复。',flush=True);z.extractall(target)
 print(json.dumps({'status':'download_md5_and_extract_complete','destination':str(target),'archive':str(archive),'official_md5':MD5},indent=2))

if __name__=='__main__':main()
