# LATI

LATI (Latex Agglutination Threshold Indicator) は、ラテックス凝集反応画像からピンク枠内の白色粒子信号を抽出し、濃度との関係を集計するための解析スクリプトです。

この環境はオフラインPCへ移行できるよう、Docker image と devcontainer で動作する構成にしています。レポート生成機能は含めていません。

## ディレクトリ構成

```text
LATI/
  main.py                         解析スクリプト
  requirements.txt                Python依存ライブラリ
  Dockerfile                      Docker image作成用
  .devcontainer/devcontainer.json VS Code Dev Containers用
  before.jpg                      切り出し画像のサンプル
  after.jpg                       旧出力例
  data/                           解析対象画像を置くフォルダ
  output/                         解析結果の出力先
```

画像ファイル名が `494_8948_260129.JPG` のように `濃度コード_画像番号_日付` 形式の場合、先頭3桁を濃度として読みます。例: `494` は `4.94` として扱います。

## オンラインPCでDocker imageを作る

オンラインPCで以下を実行します。

```powershell
docker build -t lati-detector:offline .
docker save -o lati-detector_offline.tar lati-detector:offline
```

オフラインPCへ以下をコピーしてください。

```text
lati-detector_offline.tar
LATIフォルダ一式
```

`output/` は解析結果なので、移行時に不要ならコピーしなくて構いません。

## オフラインPCでDocker imageを読み込む

オフラインPCで以下を実行します。

```powershell
docker load -i lati-detector_offline.tar
docker images lati-detector
```

`lati-detector:offline` が表示されれば準備完了です。

## Dev Containerで起動する

VS Codeで `LATI` フォルダを開き、Dev Containers の `Reopen in Container` を実行してください。

`.devcontainer/devcontainer.json` は、ビルドではなく事前に読み込んだ `lati-detector:offline` imageを使います。そのため、オフラインPCでも `pip install` は不要です。

## コマンドラインでDocker実行する

Dev Containerを使わずにDockerから直接実行する場合は、`LATI` フォルダで以下を実行します。

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace lati-detector:offline python main.py --input before.jpg --output-dir output/lati_before --save-debug
```

`data/` 全体を高速集計する場合:

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace lati-detector:offline python main.py --input data --output-dir output/lati_data --summary-only --no-overlay
```

1枚の画像をwatershed分離つきで確認する場合:

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace lati-detector:offline python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494 --save-debug
```

## main.pyの基本的な使い方

Dev Container内、またはPython環境がある端末では直接以下のように実行できます。

```powershell
python main.py --input before.jpg --output-dir output/lati_before --save-debug
python main.py --input data --output-dir output/lati_data --summary-only --no-overlay
python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494 --save-debug
```

主なオプション:

```text
--input              入力画像、フォルダ、またはglob
--output-dir         出力先フォルダ
--summary-only       高速集計モード。watershedと粒子CSVを省略
--no-overlay         オーバーレイ画像を保存しない
--save-debug         score/mask/boundaryなどの中間画像を保存
--roi auto           ピンク枠を自動検出
--overlay-outline    core または watershed。通常はcore推奨
--min-outline-score  黄色輪郭をよりタイトにしたい場合に上げる
```

## 出力ファイル

`--summary-only` なしで1枚ずつ詳しく解析した場合:

```text
*_overlay.jpg                黄色: 粒子輪郭、シアン: 粒子ピーク
*_particles.csv              粒子ごとの面積、重心、ピーク、輝度
*_score.png                  背景補正 + white top-hat のスコア画像
*_candidate_mask.png         watershed候補領域
*_outline_mask.png           表示・面積集計用の粒子コア
*_segmented_mask.png         watershed分離後の領域
*_watershed_boundaries.png   watershed境界
summary.csv                  画像ごとの集計
```

`data/` フォルダを解析した場合:

```text
summary.csv         画像ごとの集計
dose_response.csv   濃度別平均
correlation.csv     濃度とのPearson/Spearman相関
```

## 指標の意味

```text
particle_count
  局所ピーク数。凝集が強くなると粒子が合体するため、濃度と単純に比例しないことがあります。

outline_area_density
  粒子コア面積をROI面積で割った値です。

integrated_score_density
  背景補正とwhite top-hatで得た局所コントラストの総量をROI面積で割った値です。

integrated_gray_excess_density
  元のグレースケール輝度からROI背景中央値を引き、正の分だけ合計してROI面積で割った値です。
```

これまでの検証では、粒子数単独よりも `integrated_gray_excess_density` や `integrated_score_density` の方が濃度との相関が高く出ています。

## 黄色輪郭の調整

黄色輪郭が広すぎる場合:

```powershell
python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494_tight --save-debug --min-outline-score 12
```

さらにタイトにする場合:

```powershell
python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494_tighter --save-debug --outline-sigma 2.0 --min-outline-score 12
```

watershedの割当領域全体を見たい場合:

```powershell
python main.py --input data/494_8948_260129.JPG --output-dir output/lati_494_ws --save-debug --overlay-outline watershed
```

## 注意

高濃度画像をwatershedで詳細解析すると時間がかかります。濃度別平均や相関だけを見たい場合は、まず `--summary-only --no-overlay` を使ってください。
