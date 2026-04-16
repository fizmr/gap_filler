"""
main.py — gap_filler paketi için komut satırı giriş noktası.

Kullanım örnekleri
------------------
# Tüm yöntemleri çalıştır, grafik göster:
python main.py veri.csv

# Kolon adları farklıysa belirt:
python main.py veri.csv --date timestamp --value cpu_usage

# Sadece belirli yöntemler:
python main.py veri.csv --methods linear seasonal ffill

# Otomatik yöntem seçimini kapat (tüm yöntemleri çalıştır):
python main.py veri.csv --no-selector

# Backtesting de yap:
python main.py veri.csv --backtest

# Sonuçları dosyaya kaydet:
python main.py veri.csv --save-dir sonuclar/

# Grafik gösterme (sunucu ortamı):
python main.py veri.csv --no-plot
"""

import argparse
import sys
from pathlib import Path

from gap_filler import run
from gap_filler.methods import list_all, describe

# ──────────────────────────────────────────────────────────────────────────────
# 👇 BURADAN AYARLA — komut satırı argümanı verilmezse bu değerler kullanılır
DEFAULT_CSV        = "art_daily_jumpsdown_gapped.csv"
DEFAULT_DATE_COL   = "timestamp"
DEFAULT_VALUE_COL  = "value"
DEFAULT_SEP        = ","
# ──────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gap Filler — Zaman serisi boşluk doldurma aracı",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Örnekler:
  python main.py                              ← varsayılan: {DEFAULT_CSV}
  python main.py veri.csv
  python main.py veri.csv --date timestamp --value value
  python main.py veri.csv --methods linear seasonal --backtest
  python main.py veri.csv --no-selector          ← tüm yöntemleri çalıştır
  python main.py veri.csv --save-dir cikti/ --no-plot
  python main.py --list-methods
        """,
    )

    parser.add_argument(
        "csv", nargs="?", default=DEFAULT_CSV,
        help=f"Giriş CSV dosyası (varsayılan: '{DEFAULT_CSV}')"
    )
    parser.add_argument("--date",  default=DEFAULT_DATE_COL,
                        help=f"Tarih kolonu adı (varsayılan: '{DEFAULT_DATE_COL}')")
    parser.add_argument("--value", default=DEFAULT_VALUE_COL,
                        help=f"Değer kolonu adı (varsayılan: '{DEFAULT_VALUE_COL}')")
    parser.add_argument("--sep",   default=DEFAULT_SEP,
                        help=f"CSV ayracı (varsayılan: '{DEFAULT_SEP}')")
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="YÖNTEM",
        help="Uygulanacak yöntemler (boş = otomatik seçim). Örnek: --methods linear ffill seasonal"
    )
    parser.add_argument(
        "--no-selector", action="store_true",
        help="Otomatik yöntem seçimini devre dışı bırak — tüm yöntemleri çalıştır"
    )
    parser.add_argument(
        "--backtest", action="store_true",
        help="Backtesting yap (orijinal veride boşluk yoksa çalışır)"
    )
    parser.add_argument("--no-plot",  action="store_true", help="Grafik gösterme")
    parser.add_argument("--save-dir", default=None, metavar="KLASÖR",
                        help="Grafikleri ve doldurulmuş CSV'leri bu klasöre kaydet")
    parser.add_argument("--list-methods", action="store_true",
                        help="Mevcut yöntemleri listele ve çık")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_methods:
        describe()
        sys.exit(0)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"HATA: '{csv_path}' bulunamadı.")
        print("İpucu: main.py içindeki DEFAULT_CSV değişkenini güncelleyebilirsin.")
        sys.exit(1)

    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # --no-selector → auto_select=False, methods=None → tüm yöntemler
    # --methods xyz  → o yöntemler, auto_select görmezden gelinir
    auto_select_flag = not args.no_selector

    try:
        result = run(
            csv_path=csv_path,
            methods=args.methods,          # None ise selector veya tüm liste devreye girer
            date_col=args.date,
            value_col=args.value,
            sep=args.sep,
            run_backtest=args.backtest,    # FIX: 'evaluate' → 'run_backtest'
            plot=not args.no_plot,
            save_dir=args.save_dir,
            verbose=True,
            auto_select=auto_select_flag,
        )
    except KeyError as e:
        print(f"\nHATA: Kolon bulunamadı — {e}")
        print("İpucu: --date ve --value parametreleriyle kolon adlarını belirtin.")
        sys.exit(1)
    except Exception as e:
        print(f"\nHATA: {e}")
        sys.exit(1)

    # Özet
    print(f"\n{'='*50}")
    print("  Doldurma tamamlandı.")
    print(f"  Uygulanan yöntem sayısı : {len(result.filled)}")
    print(f"  Toplam boşluk bloğu     : {len(result.gaps)}")
    if result.scores is not None:
        summary = (
            result.scores.groupby("method")[["mae", "rmse"]]
            .mean().sort_values("mae").round(4)
        )
        print("\n  Backtesting sonuçları (MAE'ye göre sıralı):")
        print(summary.to_string())
    if result.gaps and not args.no_plot:
        print("\n  💡 Grafik üzerinden her boşluk için yöntem seçin,")
        print("     ardından 'Onayla & Kaydet' ile CSV'ye yazın.")
    print(f"{'='*50}\n")

    # --no-plot + --save-dir → tüm yöntemleri otomatik kaydet
    if args.no_plot and args.save_dir:
        for method_name, filled_series in result.filled.items():
            out_path = Path(args.save_dir) / f"filled_{method_name}.csv"
            filled_series.to_csv(out_path, header=True)
            print(f"  Kaydedildi: {out_path}")

    return result


if __name__ == "__main__":
    main()
