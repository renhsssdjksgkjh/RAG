import json
from pathlib import Path

from knowledge.processor.import_process.base import BaseNode, T, setup_logging
from knowledge.processor.import_process.exceptions import ValidationError
from knowledge.processor.import_process.state import ImportGraphState


class EntryNode(BaseNode):


    name = "entry"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        # 1.获取导入文件的路径以及文件所在的目录
        self.log_step("step1", "[获取文件路径]")
        file_dir = state.get("file_dir")
        import_file_path = state.get("import_file_path")

        # 2.检查文件路径是否为空
        self.log_step("step2", "[检查路径]")
        if not file_dir or not import_file_path:
            raise ValidationError("文件目录或文件不存在", self.name)

        # 3.使用标准的Path对象操作文件逻辑
        path = Path(import_file_path)

        # 4.获取上传文件的后缀
        suffix = path.suffix.lower()

        # 5.判断文件的后缀
        if suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state['pdf_path'] = import_file_path
        elif suffix == ".md":
            state["is_md_read_enabled"] = True
            state['md_path'] = import_file_path
        else:
            self.logger.debug(f"文件类型{suffix}不支持")
            raise ValidationError(f"不支持的文件类型:{suffix}", self.name)

        # 6.获取文件的标题名
        file_title = path.stem
        state["file_title"] = file_title

        # 7.返回state
        return state


if __name__ == '__main__':
    setup_logging()

    state = {
        "file_dir": r"D:\shopkeeper_brain\knowledge\processor\import_process\temp_dir",
        "import_file_path": r"D:\shopkeeper_brain\knowledge\processor\import_process\temp_dir\万用表RS-12的使用.pdf",
    }

    entry = EntryNode()
    process_state = entry.process(state)
    print(json.dumps(process_state, indent=4, ensure_ascii=False))

