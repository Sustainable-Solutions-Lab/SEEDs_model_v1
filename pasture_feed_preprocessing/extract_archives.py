"""Extract the relevant published files with their original bytes and safe paths.

ZIP/TAR extraction uses Python's standard library. For Piipponen's .7z,
install/use 7-Zip on Windows or libarchive on Linux; this script does not install
dependencies. Only the three national tables are needed for this pipeline.
"""
from pathlib import Path
import argparse,ctypes,ctypes.util,json,shutil,subprocess,tarfile,zipfile

def safe_join(root,name):
    dest=(root/name).resolve()
    if not dest.is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
    return dest

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args();r=a.root
    zpath=r/'raw/zenodo_7843730/input_data.zip'
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            for item in z.infolist():
                if item.is_dir() or item.filename.startswith('__MACOSX/') or Path(item.filename).name.startswith('.'):continue
                dest=safe_join(r/'raw/zenodo_7843730/input_extracted',item.filename);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(item))
    tpath=r/'raw/kit/residue_dataset.tar'
    if tpath.exists():
        with tarfile.open(tpath) as t:
            inventory=[]
            for m in t:
                if not m.isfile():continue
                inventory.append({'member':m.name,'bytes':m.size})
                if m.name.endswith('/crop_residue_usage_mean.nc'):
                    (r/'raw/kit/crop_residue_usage_mean.nc').write_bytes(t.extractfile(m).read())
            (r/'metadata/KIT_archive_members.json').write_text(json.dumps(inventory,indent=2))
    archive=r/'raw/zenodo_6366896/Supplementary.7z';out=r/'raw/zenodo_6366896/extracted';out.mkdir(parents=True,exist_ok=True)
    if not archive.exists():return
    seven=shutil.which('7z') or shutil.which('7zz')
    if not seven and Path(r'C:\Program Files\7-Zip\7z.exe').exists():seven=r'C:\Program Files\7-Zip\7z.exe'
    if seven:
        subprocess.run([seven,'e',str(archive),'Sheet*.csv',f'-o{out}','-y'],check=True);return
    library=ctypes.util.find_library('archive')
    if not library:raise ImportError('Extract Sheet*.csv from Supplementary.7z with 7-Zip')
    lib=ctypes.CDLL(library);lib.archive_read_new.restype=ctypes.c_void_p
    for n in ['archive_read_support_format_all','archive_read_support_filter_all','archive_read_free']:getattr(lib,n).argtypes=[ctypes.c_void_p]
    lib.archive_read_open_filename.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t];lib.archive_read_next_header.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p)];lib.archive_entry_pathname.argtypes=[ctypes.c_void_p];lib.archive_entry_pathname.restype=ctypes.c_char_p;lib.archive_read_data.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t];lib.archive_read_data.restype=ctypes.c_ssize_t
    h=lib.archive_read_new();lib.archive_read_support_format_all(h);lib.archive_read_support_filter_all(h)
    if lib.archive_read_open_filename(h,str(archive).encode(),10240)!=0:raise OSError('Cannot open .7z')
    entry=ctypes.c_void_p();buf=ctypes.create_string_buffer(2**20)
    try:
        while lib.archive_read_next_header(h,ctypes.byref(entry))==0:
            name=lib.archive_entry_pathname(entry).decode();leaf=Path(name).name
            if not (leaf.startswith('Sheet') and leaf.endswith('.csv')):continue
            with open(out/leaf,'wb') as f:
                while True:
                    n=lib.archive_read_data(h,buf,len(buf))
                    if n==0:break
                    if n<0:raise OSError('Corrupt archive')
                    f.write(buf.raw[:n])
    finally:lib.archive_read_free(h)
if __name__=='__main__':main()
