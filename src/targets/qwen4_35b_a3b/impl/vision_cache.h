#pragma once

#include "targets/qwen4_35b_a3b/impl/frontend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

namespace ninfer::targets::qwen4_35b_a3b {

// One encoder per Program. Only the final BF16 rows are position independent.
// Rows are addressed by image content: RAM holds a bounded working set and,
// when configured, one file per digest on disk backs restarts and evictions.
// Missing or invalid files are ignored; the caller then re-encodes and rewrites.
class VisionCache {
    using Rows=std::vector<std::uint16_t>;
    struct Entry {
        MediaKind kind;
        std::array<int,3> grid;
        std::array<std::uint8_t,32> digest;
        std::shared_ptr<const Rows> rows;
    };
public:
    static constexpr std::size_t kDefaultLimitBytes=128*1024*1024;
    // Mirrors VisionConfig::output_hidden; files with another width are rejected.
    static constexpr int kHidden=2048;

    explicit VisionCache(std::size_t limit_bytes=kDefaultLimitBytes)
        :limit_elements_(limit_bytes/sizeof(std::uint16_t)){}
    VisionCache(const VisionCache&)=delete;
    VisionCache& operator=(const VisionCache&)=delete;

    void configure(std::size_t limit_bytes,std::string directory,
                   std::array<std::uint8_t,32> fingerprint,std::size_t disk_limit_bytes){
        std::lock_guard lock(mutex_);
        limit_elements_=limit_bytes/sizeof(std::uint16_t);
        directory_=std::move(directory);
        fingerprint_=fingerprint;
        disk_limit_bytes_=disk_limit_bytes;
        entries_.clear();
        elements_=0;
        if(!directory_.empty()){
            std::error_code ec;
            std::filesystem::create_directories(directory_,ec);
            if(ec)directory_.clear();
        }
    }

    std::shared_ptr<const Rows> lookup(const VisionItem& item){
        std::lock_guard lock(mutex_);
        if(auto rows=find(item))return rows;
        if(directory_.empty())return {};
        Rows rows;
        if(!load_disk(item,rows))return {};
        auto shared=std::make_shared<const Rows>(std::move(rows));
        remember(item,shared);
        return shared;
    }

    void save(const VisionItem& item,Rows rows){
        if(rows.empty())return;
        std::lock_guard lock(mutex_);
        auto shared=std::make_shared<const Rows>(std::move(rows));
        remember(item,shared);
        write_disk(item,*shared);
    }

private:
    static constexpr char kMagic[8]={'N','F','V','I','S','E','M','B'};
    static constexpr std::uint32_t kFormatVersion=1;
    static constexpr std::uint32_t kMaximumTokens=32768;
    // magic[8] version[4] kind[4] grid[12] tokens[4] hidden[4] digest[32] fingerprint[32]
    static constexpr std::size_t kHeaderBytes=100;

    static void put32(std::uint8_t* out,std::uint32_t value){
        for(int i=0;i<4;++i)out[i]=static_cast<std::uint8_t>(value>>(8*i));
    }
    static std::uint32_t get32(const std::uint8_t* in){
        return std::uint32_t(in[0])|(std::uint32_t(in[1])<<8)|(std::uint32_t(in[2])<<16)|
               (std::uint32_t(in[3])<<24);
    }
    static std::uint64_t merged_tokens(std::array<int,3> grid){
        if(grid[0]<=0 || grid[1]<=0 || grid[2]<=0 || grid[1]%2 || grid[2]%2)return 0;
        return std::uint64_t(grid[0])*(grid[1]/2)*(grid[2]/2);
    }
    static std::string hex(const std::array<std::uint8_t,32>& digest){
        static constexpr char digits[]="0123456789abcdef";
        std::string text(64,'0');
        for(std::size_t i=0;i<digest.size();++i){
            text[2*i]=digits[digest[i]>>4];
            text[2*i+1]=digits[digest[i]&0xF];
        }
        return text;
    }
    std::string file_path(const std::array<std::uint8_t,32>& digest)const{
        return (std::filesystem::path(directory_)/(hex(digest)+".emb")).string();
    }
    std::shared_ptr<const Rows> find(const VisionItem& item)const{
        for(const auto& e:entries_)
            if(e.kind==item.kind && e.grid==item.grid && e.digest==item.content_digest)return e.rows;
        return {};
    }
    void remember(const VisionItem& item,const std::shared_ptr<const Rows>& rows){
        if(rows->empty() || rows->size()>limit_elements_)return;
        if(find(item))return;
        while(!entries_.empty() && elements_+rows->size()>limit_elements_){
            elements_-=entries_.front().rows->size();
            entries_.pop_front();
        }
        entries_.push_back({item.kind,item.grid,item.content_digest,rows});
        elements_+=rows->size();
    }
    bool load_disk(const VisionItem& item,Rows& rows)const{
        std::ifstream in(file_path(item.content_digest),std::ios::binary);
        if(!in)return false;
        std::array<std::uint8_t,kHeaderBytes> header{};
        if(!in.read(reinterpret_cast<char*>(header.data()),static_cast<std::streamsize>(kHeaderBytes)))
            return false;
        const auto tokens=merged_tokens(item.grid);
        if(tokens==0 || tokens>kMaximumTokens || std::memcmp(header.data(),kMagic,8)!=0 ||
           get32(header.data()+8)!=kFormatVersion ||
           get32(header.data()+12)!=static_cast<std::uint32_t>(item.kind) ||
           static_cast<int>(get32(header.data()+16))!=item.grid[0] ||
           static_cast<int>(get32(header.data()+20))!=item.grid[1] ||
           static_cast<int>(get32(header.data()+24))!=item.grid[2] ||
           get32(header.data()+28)!=tokens ||
           get32(header.data()+32)!=static_cast<std::uint32_t>(kHidden))return false;
        if(std::memcmp(header.data()+36,item.content_digest.data(),32)!=0)return false;
        if(directory_.empty() || std::memcmp(header.data()+68,fingerprint_.data(),32)!=0)return false;
        const auto count=static_cast<std::size_t>(tokens)*kHidden;
        rows.resize(count);
        if(!in.read(reinterpret_cast<char*>(rows.data()),
                    static_cast<std::streamsize>(count*sizeof(std::uint16_t))))return false;
        return true;
    }
    void write_disk(const VisionItem& item,const Rows& rows)const{
        if(directory_.empty() || rows.empty())return;
        const auto tokens=merged_tokens(item.grid);
        if(tokens==0 || tokens>kMaximumTokens || rows.size()!=tokens*kHidden)return;
        std::array<std::uint8_t,kHeaderBytes> header{};
        std::memcpy(header.data(),kMagic,8);
        put32(header.data()+8,kFormatVersion);
        put32(header.data()+12,static_cast<std::uint32_t>(item.kind));
        put32(header.data()+16,static_cast<std::uint32_t>(item.grid[0]));
        put32(header.data()+20,static_cast<std::uint32_t>(item.grid[1]));
        put32(header.data()+24,static_cast<std::uint32_t>(item.grid[2]));
        put32(header.data()+28,static_cast<std::uint32_t>(tokens));
        put32(header.data()+32,static_cast<std::uint32_t>(kHidden));
        std::memcpy(header.data()+36,item.content_digest.data(),32);
        std::memcpy(header.data()+68,fingerprint_.data(),32);
        const auto path=file_path(item.content_digest);
        const auto temporary=path+".tmp."+std::to_string(static_cast<long long>(::getpid()));
        std::ofstream out(temporary,std::ios::binary|std::ios::trunc);
        if(!out)return;
        out.write(reinterpret_cast<const char*>(header.data()),static_cast<std::streamsize>(kHeaderBytes));
        out.write(reinterpret_cast<const char*>(rows.data()),
                  static_cast<std::streamsize>(rows.size()*sizeof(std::uint16_t)));
        out.close();
        if(!out){
            std::error_code ec;
            std::filesystem::remove(temporary,ec);
            return;
        }
        std::error_code ec;
        std::filesystem::rename(temporary,path,ec);
        if(ec){
            std::filesystem::remove(temporary,ec);
            return;
        }
        prune_disk();
    }
    void prune_disk()const{
        if(disk_limit_bytes_==0)return;
        std::error_code ec;
        struct Item {
            std::filesystem::file_time_type time;
            std::filesystem::path path;
            std::uintmax_t bytes;
        };
        std::vector<Item> files;
        std::uintmax_t total=0;
        for(const auto& entry:std::filesystem::directory_iterator(directory_,ec)){
            if(ec)break;
            if(!entry.is_regular_file(ec) || entry.path().extension()!=".emb")continue;
            const auto bytes=entry.file_size(ec);
            if(ec)continue;
            files.push_back({entry.last_write_time(ec),entry.path(),bytes});
            total+=bytes;
        }
        if(total<=disk_limit_bytes_)return;
        std::sort(files.begin(),files.end(),[](const Item& left,const Item& right){
            return left.time<right.time;
        });
        const auto target=disk_limit_bytes_/4*3;
        for(const auto& file:files){
            if(total<=target)break;
            std::error_code remove_ec;
            if(std::filesystem::remove(file.path,remove_ec))total-=file.bytes;
        }
    }

    mutable std::mutex mutex_;
    std::size_t limit_elements_;
    std::string directory_;
    std::array<std::uint8_t,32> fingerprint_{};
    std::size_t disk_limit_bytes_=0;
    std::deque<Entry> entries_;
    std::size_t elements_=0;
};

} // namespace ninfer::targets::qwen4_35b_a3b
