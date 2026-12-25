<div dir="rtl">

# Imowledge

تصویرهای اطلاعات‌دار (دیاگرام، اسلاید، جدول، سند) را به پایگاه دانش و گراف قابل جست‌وجو تبدیل می‌کند. هر نتیجه به تصویر اصلی برمی‌گردد.


## اجرای سریع

</div>

```bash
ollama pull gemma4
pip install "imowledge[server]"
export IMOWLEDGE_MODEL=ollama:gemma4
imowledge add ./my_images
imowledge serve        # http://localhost:8000
```

<div dir="rtl">

توضیح کامل (Docker، مدل‌ها، schema سفارشی و انتشار) در [README.md](README.md) است.

</div>
