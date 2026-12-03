"""Optional downloader for the published small CSV files; checksum verified.
Does not claim experimental validation, nor redistribute the raw files.
"""
import argparse,hashlib,json,time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen,Request

FILES={
'Temperature1.csv':'a5d990fbcb982a093fb0d0fc51253c40',
'Temperature2.csv':'7f6abbbd45be82aa8075bcf22f5aa7ff',
'Temperature 3.csv':'11aefa31597d703ad0b2a2b2a979c8a5',
'Temperature 4.csv':'6a76f6d7eb35550aed51d464c0d2f999',
'Test1_freezing_front.csv':'107f35e1f38db063d700cb29011c0f84',
'Test1_frostheave.csv':'3136debc3379f25fcf83849173f4af53',
'Test1_Freezing_water_content_profiles.csv':'fdd0807f7a878153012f2bb1dcd1d089',
'Test2_freezing_front.csv':'f92969c44e7467b87a520ea5119a62a7',
'Test2_Frost heave.csv':'d914b203eeca4d3872b6b4d930a6dfd3',
'Test2_Freezing_water_content_profiles.csv':'4c0fe0571e63adeec0d09a4ea006fd0f',
'Test2_Water uptake during freezing.csv':'a56970e26e96b07b20f84b85883fbe95',
'Test3_freezing_front.csv':'048ca79c2c5a9df36e3de50d8cb2e31d',
'Test3_Frost heave.csv':'f6c224a7d534bd6a56349e3ad95866fd',
'Test3_Freezing_water_content_profiles.csv':'4defdead938c7ce0358038d0096493ed',
'Test4_freezing_front.csv':'8e28fa4b86c53ceb1322bb2155529d4f',
'Test4_Frost heave.csv':'94973ab1b035ece583ef5217d0e7e414',
'Test4_Freezing_water_content_profiles.csv':'fdae4e46d9a17161593b7d6c4aabfb91',
'Test4_Water uptake during freezing.csv':'ca0db76837ab184f142e19eda3f434a1',
'Test4_Freezing front temperature.csv':'79b01bd9889b4d501c2ed36937a7efd2',
}

def main(out,manifest_only=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for name,md5 in FILES.items():
        url='https://zenodo.org/records/15800551/files/'+quote(name)+'?download=1';p=out/name;row=dict(file=name,expected_md5=md5,url=url,status='not_downloaded')
        if p.is_file() and hashlib.md5(p.read_bytes()).hexdigest()==md5:row['status']='verified'
        elif not manifest_only:
            try:
                with urlopen(Request(url,headers={'User-Agent':'CryoGeoLab/0.9.3 research data retrieval'}),timeout=40) as f:data=f.read(10_000_001)
                if len(data)>10_000_000 or hashlib.md5(data).hexdigest()!=md5:raise ValueError('file size or published MD5 mismatch')
                temp=p.with_suffix('.csv.part');temp.write_bytes(data);temp.replace(p);row['status']='verified'
            except Exception as e:row.update(status='failed',message=str(e))
            time.sleep(1)
        rows.append(row);print(name,row['status'],flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(source='https://zenodo.org/records/15800551',files=rows),indent=2))
    return 0 if manifest_only or all(r['status']=='verified' for r in rows) else 1
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--manifest-only',action='store_true');v=a.parse_args();raise SystemExit(main(v.out,v.manifest_only))
