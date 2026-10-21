import base64
import dataclasses
import logging
import re
import time
from collections import deque
from pathlib import Path
from typing import Tuple, Set, List, Optional, Dict, Deque

from openai import OpenAI

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.config import get_config
from knowledge.processor.import_process.exceptions import StateFieldError, FileProcessingError, ImageProcessingError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients


@dataclasses.dataclass
class ImageContext:

    heading: str
    pre_text: str
    post_text: str


@dataclasses.dataclass
class ImageInfo:

    name: str
    path: str
    context: ImageContext


class MdFileHandler:
    def __init__(self, logger: logging.Logger, node_name: str):
        self.logger = logger
        self.node_name = node_name

    def read_md(self, state) -> Tuple[str, Path, Path]:

        md_path = state.get("md_path", "")
        if not md_path:
            raise StateFieldError(node_name=self.node_name, field_name="md_path", expected_type=str)

        md_path_obj = Path(md_path)  
        if not md_path_obj.exists():
            raise FileProcessingError(f"md文件路径无效：{md_path}", node_name=self.node_name)
        with open(md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()
        image_dir = md_path_obj.parent / "images"
        return md_content, md_path_obj, image_dir

    def backup_md(self, md_path_obj: Path, new_md_content: str) -> str:
        self.logger.info(f"正在备份md文件：{md_path_obj}")
        new_file_path = md_path_obj.with_name(f"{md_path_obj.stem}_new{md_path_obj.suffix}")
        try:
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"备份成功：{new_file_path}")
        except IOError as e:
            self.logger.error(f"备份失败：{new_file_path}:{e}")
            raise ImageProcessingError(message=f"备份失败：{new_file_path}:{e}", node_name=self.node_name)
        return str(new_file_path)


class ImageScanner:

    def __init__(self, logger):
        self.logger = logger

    def scan_img_dir(self, image_dir: Path, md_content: str, image_extensions: Set[str], context_length: int) -> List[
        ImageInfo]:

        image_list: List[ImageInfo] = []
        for img_path in Path(image_dir).iterdir():
            if not img_path.is_file():
                self.logger.warning(f"图片目录下存在非文件：{img_path}")
                continue
            if img_path.suffix.lower() not in image_extensions:
                self.logger.warning(f"图片目录下存在非图片文件：{img_path}")
                continue
            ctx = self._find_context(md_content, img_path.name, context_length)
            if ctx is None:
                self.logger.warning(f"MD文件中未找到图片：{img_path.name}的引用")
                continue
            image_list.append(ImageInfo(img_path.name, str(img_path), ctx))
        self.logger.info(f"找到了{len(image_list)}张图片")
        return image_list

    
    def _find_context(self, md_content: str, img_name: str, max_chars: int = 200) -> Optional[ImageContext]:
       
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
        md_lines = md_content.split("\n")
        for line_idx, line in enumerate(md_lines):
            if not pattern.search(line):
                continue

    
            prev_title, prev_boundary = self._find_heading_above(md_lines, line_idx)
            pre_content = md_lines[prev_boundary + 1:line_idx]
            img_pre = self._extract_limited_context(pre_content, max_chars, direction="front")

           
            next_boundary = self._find_heading_below(md_lines, line_idx)
            post_content = md_content[line_idx + 1: next_boundary]
            img_post = self._extract_limited_context(post_content, max_chars, direction="end")

           
            return ImageContext(
                heading=prev_title,  
                pre_text=img_pre,  
                post_text=img_post 
            )
        return None

   
    @staticmethod
    def _find_heading_above(md_lines: List[str], from_idx: int) -> Tuple[str, int]:
     
        for i in range(from_idx - 1, -1, -1):
            if re.match(r"^#{1,6}\s+", md_lines[i]):
                return md_lines[i], i
        return "", -1

    @staticmethod
    def _find_heading_below(md_lines: List[str], from_idx: int) -> int:
     
        for i in range(from_idx + 1, len(md_lines), 1):
            
            if re.match(r"^#{1,6}\s+", md_lines[i]):
                return i
        return len(md_lines)

    @staticmethod
    def _extract_limited_context(pre_content: List[str], max_chars: int, direction: str) -> str:
    
        current_paragraph: List[str] = []  
        paragraphs: List[str] = []  

        for line in pre_content:
            is_blank_line = not line.strip()
            is_other_image = re.match(r"^!\[.*?\]\(.*?\)$", line.strip())
            if is_blank_line or is_other_image:
                if current_paragraph:
                    paragraphs.append("\n".join(current_paragraph))
                    current_paragraph = []
                continue
            current_paragraph.append(line)
        if current_paragraph:
            paragraphs.append("\n".join(current_paragraph))
        if direction == "front":
            paragraphs.reverse()  

        total = 0  
        selected: List[str] = []  

        for para in paragraphs:
            if total + len(para) > max_chars and selected:
                break
            selected.append(para)
            total += len((para))

        if direction == "front":
            selected.reverse()  

        return "\n\n".join(selected)  



class VLMSummarizer:

    def __init__(self, logger):
        self.logger = logger

   
    def summarize_all(self, document_title: str, image_list: List[ImageInfo], vl_model: str,
                      requests_per_minute: int) -> Dict[str, str]:
        summaries: Dict[str, str] = {}
        requests_timestamps: Deque[float] = deque()

        try:
            client = AIClients.get_openai()
        except Exception as e:
            self.logger.warning(f"VLM不可用,跳过图片摘要生成:{e}")
            for img in image_list:
                summaries[img.name] = "图片描述默认值"
            return summaries

        for img in image_list:
            self._enforce_rate_limit(requests_timestamps, requests_per_minute)
            summaries[img.name] = self._summarize_one(client, vl_model, document_title, img)
        self.logger.info(f"生成{len(summaries)}张图片摘要")
        return summaries

    def _summarize_one(self, client: OpenAI, vl_model: str, document_title: str, img: ImageInfo) -> str:
       
        parts = [p for p in (img.context.heading, img.context.pre_text, img.context.post_text) if p]
        final_context = "\n".join(parts) if parts else "暂无可用上下文"
        try:
            with open(img.path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return "暂无图片"

        try:
            resp = client.chat.completions.create(
                model=vl_model,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
                                f"背景信息：\n"
                                f"  1. 所属文档标题：\"{document_title}\"\n"
                                f"  2. 图片上下文：{final_context}\n"
                                f"请结合图片内容和上述上下文信息，"
                                f"用中文简要总结这张图片的内容，"
                                f"生成一个精准的中文标题（不要包含图片二字）。"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}"
                            },
                        },
                    ],
                }],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            self.logger.warning(f"图片摘要生成失败 {img.path}: {e}")
            return "图片描述"

    def _enforce_rate_limit(self, timestamps: Deque[float], max_requests: int, window: int = 60):
     
        now = time.time()
        
        while timestamps and now - timestamps[0] >= window:
            timestamps.popleft()
       
        if len(timestamps) >= max_requests:
        
            sleep_duration = window - (now - timestamps[0])
            if sleep_duration > 0:
                self.logger.info(f"达到速率限制，暂停{sleep_duration:.2f}秒...")
                time.sleep(sleep_duration)
     
            now = time.time()
            while timestamps and now - timestamps[0] >= window:
                timestamps.popleft()

        timestamps.append(now)


class ImageUploader:

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def upload_and_replace(self, document_name, md_content, images_summaries, image_list, minio_bucket,
                           minio_base_url) -> str:
   
        remote_urls = self._upload_all(document_name, image_list, minio_bucket, minio_base_url)

        new_md_content = self._replace_in_md(md_content, images_summaries, remote_urls)

        return new_md_content

    def _upload_all(self, document_name: str, image_list: List[ImageInfo], minio_bucket: str, minio_base_url: str) -> \
            List[str]:
        """上传图片"""
        remote_urls: Dict[str, str] = {}
        try:
            minio_client = StorageClients.get_minio_client()
        except Exception as e:
            self.logger.warning(f"MinIO不可用,所有图片保留本地路径：{e}")
            for img in image_list:
                remote_urls[img.name] = img.path 
            return remote_urls

        for img in image_list:
            object_name = f"{document_name}/{img.name}"
            try:
                minio_client.fput_object(minio_bucket, object_name, img.path)
                remote_url = (f"{minio_base_url}/{minio_bucket}/{object_name}")
                self.logger.info(f"图片上传成功：{img.name}")
                remote_urls[img.name] = remote_url
            except Exception as e:
                self.logger.warning(f"图片上传失败：{img.name},保留本地路径")
                remote_urls[img.name] = img.path
        self.logger.info(f"成功上传{len(remote_urls)}张图片到MinIO")
        return remote_urls

    def _replace_in_md(self, md_content: str, images_summaries: Dict[str, str], remote_urls: List[str]) -> str:

        pattern = re.compile(r"!\[(.*?)\]\((.*?)\)")

        def replacer(match: re.Match) -> str:
            original_path = match.group(2).strip()
            file_name_in_md = Path(original_path).name
            for img_name, summery in images_summaries.items():
                if file_name_in_md == img_name:
                    return f"![{summery}]({remote_urls[img_name]})"
            return match.group(0)  

        return pattern.sub(replacer, md_content)


# --定义主节点--
class MarkDownImageNode(BaseNode):
    
    name = "md_img_node"

    def __init__(self):
        super().__init__()
        self.file_handler = MdFileHandler(self.logger, self.name)
        self.scanner = ImageScanner(self.logger)
        self.summarizer = VLMSummarizer(self.logger)
        self.uploader = ImageUploader(self.logger)

    def process(self, state: ImportGraphState) -> ImportGraphState:
  

        config = get_config()

        self.log_step("step1", "读取MD文件内容,路径以及图片的目录...")
        # 1.读取文件,如果没有图片路径，直接返回内容
        md_content, md_path_obj, image_dir = self.file_handler.read_md(state)
        if not image_dir.exists():
            self.logger.warning(f"文件{md_path_obj.name}暂无图片要处理")
            state['md_content'] = md_content
            return state

        # 2.扫描图片 & 提取上下文
        self.log_step("step2", "准备开始扫描图片目录")
        image_list: List[ImageInfo] = self.scanner.scan_img_dir(image_dir, md_content,
                                                                image_extensions=config.image_extensions,
                                                                context_length=config.img_content_length)

        # 3.VLM生成摘要
        self.log_step("step3", "VLM生成图片摘要")
        summaries = self.summarizer.summarize_all(
            document_title=md_path_obj.name,  # MD文件名称
            image_list=image_list,  # MD中图片列表
            vl_model=config.vl_model,  # VLM模型名称
            requests_per_minute=config.requests_per_minute  # 每分钟请求次数限制
        )
        print(summaries)

        # 4.上传& 替换
        self.log_step("step4", "上传和替换MD图片")
        new_md_content = self.uploader.upload_and_replace(
            document_name=md_path_obj.stem,  # MD文件名称，不含扩展名
            md_content=md_content,  # MD文件内容
            images_summaries=summaries,  # 图片摘要  图片名称=图片摘要
            image_list=image_list,  # 图片列表
            minio_bucket=config.minio_bucket,  # MinIO存储桶名称
            minio_base_url=config.get_minio_base_url(),  # MinIO访问地址
        )

        # 5.备份
        self.file_handler.backup_md(md_path_obj, new_md_content)

        # 6.更新并返回
        state["md_content"] = new_md_content

        return state


if __name__ == "__main__":
    setup_logging()
    node = MarkDownImageNode()
    state = {
        "md_path": r"D:\shopkeeper_brain\knowledge\processor\import_process\temp_dir\万用表RS-12的使用\auto\万用表RS-12的使用.md"
    }
    node.process(state)
