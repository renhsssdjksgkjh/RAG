import json
import os
import subprocess
import time
from pathlib import Path
from typing import Tuple

from knowledge.processor.import_process.base import BaseNode, setup_logging, T
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError, PdfConversionError


class PdfToMdNode(BaseNode):
    name = "pdf_to_md_node"

    def process(self, state: T) -> T:

        # 1.对参数校验
        import_file_path, file_dir_path = self._validate_state_inputs_path(state)

        # 2.利用MinerU解析pdf为md
        processed_code = self._execute_mineru(import_file_path, file_dir_path)
        if processed_code != 0:
            raise PdfConversionError("pdf转md失败", self.name)

        # 3.获取md的path
        md_path = self._get_md_paths(import_file_path, file_dir_path)

        # 4.更新state字典的md_path字段
        state["md_path"] = md_path

        # 5.返回更新后的state
        return state

    def _validate_state_inputs_path(self, state) -> Tuple[Path, Path]:


        self.log_step("step1", "对状态的路径输入参数进行校验")

        # 1.获取pdf文件路径
        import_file_path = state.get("import_file_path", "")

        # 2.获取解析后的输出目录
        file_dir = state.get("file_dir", "")

        # 3.判断文件是否存在
        if not import_file_path:
            raise ValidationError("解析的文件不存在", self.name)

        # 4.用Path标准化路径
        import_file_path_obj = Path(import_file_path)

        # 5.校验是一个真实的路径
        if not import_file_path_obj.exists():
            raise FileProcessingError("解析的文件路径不是真实存在路径", self.name)

        # 6.判断输出目录是否为空,就取输入文件的目录作为输出目录
        if not file_dir:
            file_dir = import_file_path_obj.parent

        # 7.用Path标准化路径
        file_dir_obj = Path(file_dir)

        # 8.打印日志
        self.log_step(f"解析的pdf文件完成路径：{import_file_path}")
        self.log_step(f"解析后MD文件输出目录：{file_dir}")

        return (import_file_path_obj, file_dir_obj)  # 返回元组

    def _execute_mineru(self, import_file_path: Path, file_dir_path: Path) -> int:

        self.log_step("step2", "执行MinerU解析 PDF to MarkDown")

        # 1.定位 mineru 可执行文件：优先读 .env 配置，读不到则回落到 PATH 查找
        mineru_cmd = os.getenv("MINERU_EXECUTABLE", "mineru")

        # 2.构建命令
        cmd = [mineru_cmd, "-p", str(import_file_path), "-o", str(file_dir_path), "--backend", "pipeline", "--device", "cpu"]

        process_start_time = time.time()

        # 3.执行命令 （子进程执行命令）
        proc = subprocess.Popen(
            args=cmd,
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT,  
            errors="replace", 
            text=True,  
            encoding="utf-8",  
            bufsize=1  
        )
        # 3.打印子进程日志信息
        for line in proc.stdout:
            self.logger.info(f"执行mineru产生的日志: {line}")

        # 4.等待子进程执行完成
        processed_code = proc.wait()

        process_end_time = time.time()

        if processed_code == 0:
            self.logger.info(
                f"执行mineru解析PDF文件成功{import_file_path.name}，耗时：{process_end_time - process_start_time:.2f}秒")
        else:
            self.logger.error(f"执行mineru解析PDF文件失败{import_file_path.name}，错误码processed_code：{processed_code}")

        # 返回状态码
        return processed_code

    def _get_md_paths(self, import_file_path, file_dir_path):

        file_name = import_file_path.stem
        md_path = file_dir_path / file_name / "auto" / f"{file_name}.md"
        return str(md_path)



if __name__ == "__main__":
    setup_logging()
    pdf_to_md_node = PdfToMdNode()
    pdf_to_md_node_init_state = {
        "import_file_path": r"D:\shopkeeper_brain\knowledge\processor\import_process\temp_dir\万用表RS-12的使用.pdf",
        "file_dir": r"D:\shopkeeper_brain\knowledge\processor\import_process\temp_dir"
    }
    processed_result = pdf_to_md_node.process(pdf_to_md_node_init_state)
    print(json.dumps(processed_result, indent=4, ensure_ascii=False))

