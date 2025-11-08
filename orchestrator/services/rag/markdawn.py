import re
from typing import List

def escape_markdown_v2(text: str) -> str:
    if text is None:
        return ""
    escape_chars = r'_*[]()~`>#+-=|{}.!'
    out = []
    for ch in text:
        if ch in escape_chars:
            out.append('\\' + ch)
        else:
            out.append(ch)
    return "".join(out)

def format_cocktail_markdown(raw: str) -> str:
    """
    Форматирует ответ модели в MarkdownV2 для Telegram.
    Обрабатывает заголовки ###, ####, списки и другую разметку.
    """
    if not raw:
        return ""

    lines = [ln.rstrip() for ln in raw.splitlines()]
    out_lines: List[str] = []
    
    for line in lines:
        if not line.strip():
            out_lines.append("")
            continue
            
        # Обработка заголовков ###
        if line.startswith('### '):
            # Убираем ### и форматируем как жирный текст
            title = line[4:].strip()
            if ':' in title:
                # Если есть двоеточие (например: "Освежающий безалкогольный коктейль: **Apricot Mocktail**")
                parts = title.split(':', 1)
                main_title = parts[0].strip()
                subtitle = parts[1].strip() if len(parts) > 1 else ""
                # Убираем ** из подзаголовка и форматируем курсивом
                subtitle = subtitle.replace('**', '').strip()
                if subtitle:
                    out_lines.append(f"*{escape_markdown_v2(main_title)}:* _{escape_markdown_v2(subtitle)}_")
                else:
                    out_lines.append(f"*{escape_markdown_v2(main_title)}*")
            else:
                # Простой заголовок
                clean_title = line.replace('###', '').strip()
                out_lines.append(f"*{escape_markdown_v2(clean_title)}*")
                
        # Обработка подзаголовков ####
        elif line.startswith('#### '):
            subtitle = line[5:].strip()
            out_lines.append(f"*{escape_markdown_v2(subtitle)}:*")
            
        # Обработка списков с дефисами
        elif line.strip().startswith('- '):
            item = line.strip()[2:].strip()  # Убираем "- "
            # Обрабатываем элементы с `кодом` (количествами)
            item = re.sub(r'`([^`]+)`', r'`\1`', item)  # Сохраняем `код` разметку
            out_lines.append(f"• {escape_markdown_v2(item)}")
            
        # Обработка нумерованных списков
        elif re.match(r'^\d+\.\s', line.strip()):
            # Сохраняем нумерацию
            match = re.match(r'^(\d+\.)\s*(.*)', line.strip())
            if match:
                number = match.group(1)
                text = match.group(2)
                text = re.sub(r'`([^`]+)`', r'`\1`', text)
                out_lines.append(f"{escape_markdown_v2(number)} {escape_markdown_v2(text)}")
                
        # Обработка курсивного текста (обычно описания)
        elif line.strip().startswith('*') and line.strip().endswith('*'):
            italic_text = line.strip()[1:-1].strip()  # Убираем * с обеих сторон
            out_lines.append(f"_{escape_markdown_v2(italic_text)}_")
            
        # Обработка разделителей
        elif line.strip() == '---':
            out_lines.append("\\-\\-\\-")
            
        # Обработка обычного текста с **жирным** форматированием
        elif '**' in line:
            # Заменяем **жирный** на *жирный* для Telegram
            formatted_line = re.sub(r'\*\*(.*?)\*\*', r'*\1*', line)
            out_lines.append(escape_markdown_v2(formatted_line))
            
        # Обработка текста с `кодом`
        elif '`' in line:
            # Сохраняем `код` разметку
            parts = re.split(r'(`[^`]+`)', line)
            formatted_parts = []
            for part in parts:
                if part.startswith('`') and part.endswith('`'):
                    formatted_parts.append(part)  # Оставляем как есть
                else:
                    formatted_parts.append(escape_markdown_v2(part))
            out_lines.append(''.join(formatted_parts))
            
        # Обычный текст
        else:
            out_lines.append(escape_markdown_v2(line))
    
    # Убираем лишние пустые строки (максимум одна подряд)
    final_lines = []
    prev_empty = False
    for line in out_lines:
        if line == "":
            if not prev_empty:
                final_lines.append(line)
            prev_empty = True
        else:
            final_lines.append(line)
            prev_empty = False
    
    return "\n".join(final_lines)